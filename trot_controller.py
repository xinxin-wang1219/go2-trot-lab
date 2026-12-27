"""Joint-space trot controller for the Unitree Go2 MuJoCo model."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import mujoco
import numpy as np


@dataclass
class TrotConfig:
    period: float = 0.40
    duty: float = 0.50
    lift_height: float = 0.04
    nominal_foot_z: float = -0.265
    link_length: float = 0.213
    kp: float = 300.0
    kd: float = 8.0
    ramp_time: float = 0.50
    feedback: bool = True
    velocity_ki: float = 0.20
    max_stride_bias: float = 0.08


# Actuator order in the official Go2 model: FR, FL, RR, RL.
# Diagonal pairs FL+RR and FR+RL are half a cycle apart.
LEGS = (
    {"name": "FR", "offset": 0.0, "phase": 0.5, "side": 1.0},
    {"name": "FL", "offset": 1.0, "phase": 0.0, "side": -1.0},
    {"name": "RR", "offset": 2.0, "phase": 0.0, "side": 1.0},
    {"name": "RL", "offset": 3.0, "phase": 0.5, "side": -1.0},
)


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def leg_ik(dx: float, dz: float, link: float) -> Tuple[float, float]:
    """Two-link planar IK matching the thigh/calf axes of the Go2 MJCF."""
    radius_sq = dx * dx + dz * dz
    cos_knee = (radius_sq - 2.0 * link * link) / (2.0 * link * link)
    cos_knee = float(np.clip(cos_knee, -1.0, 1.0))
    knee = -math.acos(cos_knee)
    thigh = math.atan2(-dx, -dz) - math.atan2(
        link * math.sin(knee), link + link * math.cos(knee)
    )
    return thigh, knee


def body_velocity(model: mujoco.MjModel, data: mujoco.MjData) -> Tuple[float, float, float]:
    """Return body-frame forward, lateral and vertical base velocity."""
    rotation = data.xmat[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")]
    # MuJoCo stores a 3x3 row-major rotation matrix: world = R * body.
    forward_world = rotation.reshape(3, 3)[:, 0]
    lateral_world = rotation.reshape(3, 3)[:, 1]
    up_world = rotation.reshape(3, 3)[:, 2]
    linear_world = data.qvel[:3]
    return (
        float(np.dot(linear_world, forward_world)),
        float(np.dot(linear_world, lateral_world)),
        float(np.dot(linear_world, up_world)),
    )


def body_tilt_deg(data: mujoco.MjData) -> float:
    w, x, y, _z = data.qpos[3:7]
    cos_tilt = np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)
    return float(math.degrees(math.acos(float(cos_tilt))))


def body_yaw_rad(data: mujoco.MjData) -> float:
    w, x, y, z = data.qpos[3:7]
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class Go2TrotController:
    """Finite-state trot controller with joint-space PD output."""

    def __init__(self, model: mujoco.MjModel, config: TrotConfig | None = None):
        self.model = model
        self.config = config or TrotConfig()
        self.joint_ids = self.model.actuator_trnid[:, 0].copy()
        self.qpos_index = self.model.jnt_qposadr[self.joint_ids].copy()
        self.dof_index = self.model.jnt_dofadr[self.joint_ids].copy()
        self.torque_limit = self.model.actuator_ctrlrange.copy()
        self.q_home = self.model.key_qpos[0, self.qpos_index].copy()

        self.mode = "standing"
        self.mode_time = 0.0
        self.phase_time = 0.0
        self.velocity_command = 0.0
        self.stride_bias = 0.0

    def start(self, velocity_command: float) -> None:
        self.velocity_command = float(np.clip(velocity_command, -0.5, 0.5))
        self.mode = "takeoff"
        self.mode_time = 0.0
        self.phase_time = 0.0
        self.stride_bias = 0.0

    def stop(self) -> None:
        if self.mode in ("takeoff", "trotting"):
            self.mode = "landing"
            self.mode_time = 0.0

    def _joint_targets(self) -> np.ndarray:
        cfg = self.config
        stride = self.velocity_command * cfg.duty * cfg.period + self.stride_bias
        targets = self.q_home.copy()

        for leg in LEGS:
            phase = (self.phase_time / cfg.period + leg["phase"]) % 1.0
            if phase < cfg.duty:
                progress = phase / cfg.duty
                dx = stride * (0.5 - progress)
                dz = cfg.nominal_foot_z
            else:
                progress = (phase - cfg.duty) / (1.0 - cfg.duty)
                dx = stride * (-0.5 + progress)
                dz = cfg.nominal_foot_z + cfg.lift_height * math.sin(math.pi * progress)

            thigh, knee = leg_ik(dx, dz, cfg.link_length)
            index = int(leg["offset"]) * 3
            targets[index] = 0.0
            targets[index + 1] = thigh
            targets[index + 2] = knee
        return targets

    def update(self, data: mujoco.MjData) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        cfg = self.config
        dt = float(self.model.opt.timestep)
        actual_vx, actual_vy, actual_vz = body_velocity(self.model, data)

        if self.mode == "standing":
            q_desired = self.q_home.copy()

        elif self.mode == "takeoff":
            self.mode_time += dt
            self.phase_time += dt
            ratio = min(1.0, self.mode_time / cfg.ramp_time)
            blend = ratio * ratio * (3.0 - 2.0 * ratio)
            gait_target = self._joint_targets()
            q_desired = (1.0 - blend) * self.q_home + blend * gait_target
            if ratio >= 1.0:
                self.mode = "trotting"
                self.mode_time = 0.0

        elif self.mode == "trotting":
            self.mode_time += dt
            if cfg.feedback:
                speed_error = float(np.clip(self.velocity_command - actual_vx, -0.4, 0.4))
                self.stride_bias = float(
                    np.clip(
                        self.stride_bias + cfg.velocity_ki * speed_error * dt,
                        -cfg.max_stride_bias,
                        cfg.max_stride_bias,
                    )
                )
            self.phase_time += dt
            q_desired = self._joint_targets()

        elif self.mode == "landing":
            self.mode_time += dt
            self.phase_time += dt
            ratio = min(1.0, self.mode_time / cfg.ramp_time)
            blend = ratio * ratio * (3.0 - 2.0 * ratio)
            gait_target = self._joint_targets()
            q_desired = (1.0 - blend) * gait_target + blend * self.q_home
            if ratio >= 1.0:
                self.mode = "standing"
                self.mode_time = 0.0
        else:
            raise RuntimeError(f"Unknown controller mode: {self.mode}")

        q = data.qpos[self.qpos_index]
        qd = data.qvel[self.dof_index]
        torque = cfg.kp * (q_desired - q) - cfg.kd * qd
        torque = np.clip(torque, self.torque_limit[:, 0], self.torque_limit[:, 1])
        stride = self.velocity_command * cfg.duty * cfg.period + self.stride_bias
        info = {
            "mode": self.mode,
            "stride_m": stride,
            "stride_bias_m": self.stride_bias,
            "phase_time_s": self.phase_time,
            "vx_body_mps": actual_vx,
            "vy_body_mps": actual_vy,
            "vz_body_mps": actual_vz,
            "velocity_command_mps": self.velocity_command,
        }
        return q_desired, torque, info
