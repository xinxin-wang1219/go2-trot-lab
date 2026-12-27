"""Simulation runner and metrics for the Go2 trot project."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import mujoco
import numpy as np

from trot_controller import (
    Go2TrotController,
    TrotConfig,
    body_tilt_deg,
    body_velocity,
    body_yaw_rad,
    wrap_angle,
)


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "assets" / "go2" / "lab_scene.xml"
RESULTS_DIR = ROOT / "results"

MODE_TO_CODE = {"standing": 0, "takeoff": 1, "trotting": 2, "landing": 3}


@dataclass
class EpisodeMetrics:
    controller: str
    feedback: bool
    command_mps: float
    completed: bool
    fell: bool
    fall_time_s: float
    mean_speed_mps: float
    speed_mae_mps: float
    speed_rmse_mps: float
    travel_x_m: float
    lateral_deviation_m: float
    max_tilt_deg: float
    max_yaw_deg: float
    final_height_m: float
    final_tilt_deg: float
    final_stop_speed_norm: float
    final_stride_bias_m: float


def load_simulation():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    model.opt.timestep = 0.001
    return model, data


def run_episode(
    command_mps: float,
    feedback: bool = True,
    duration: float = 8.0,
    start_time: float = 0.5,
    stop_time: float = 5.5,
     period: float | None = None,
    telemetry_path: Path | None = None,
) -> EpisodeMetrics:
    model, data = load_simulation()
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.ctrl[:] = 0.0

    if period is not None and period <= 0:
        raise ValueError("period must be positive")
    cfg = TrotConfig(
        feedback=feedback,
        period=0.40 if period is None else float(period),
    )
    controller = Go2TrotController(model, cfg)
    start_x = float(data.qpos[0])
    start_y = float(data.qpos[1])
    started = False
    stop_requested = False
    fell = False

    times: List[float] = []
    qpos_log: List[np.ndarray] = []
    qvel_log: List[np.ndarray] = []
    qdes_log: List[np.ndarray] = []
    torque_log: List[np.ndarray] = []
    vx_log: List[float] = []
    yaw_log: List[float] = []
    mode_log: List[int] = []
    stride_log: List[float] = []
    bias_log: List[float] = []

    while data.time < duration - 1e-12:
        if not started and data.time >= start_time:
            controller.start(command_mps)
            started = True
        if started and not stop_requested and data.time >= stop_time:
            controller.stop()
            stop_requested = True

        q_des, torque, info = controller.update(data)
        data.ctrl[:] = torque
        mujoco.mj_step(model, data)

        tilt = body_tilt_deg(data)
        vx, _vy, _vz = body_velocity(model, data)
        yaw = body_yaw_rad(data)

        times.append(float(data.time))
        qpos_log.append(data.qpos.copy())
        qvel_log.append(data.qvel.copy())
        qdes_log.append(q_des.copy())
        torque_log.append(torque.copy())
        vx_log.append(vx)
        yaw_log.append(yaw)
        mode_log.append(MODE_TO_CODE[info["mode"]])
        stride_log.append(float(info["stride_m"]))
        bias_log.append(float(info["stride_bias_m"]))

        if data.qpos[2] < 0.12 or tilt > 40.0:
            fell = True
            break

    t = np.asarray(times)
    vx_arr = np.asarray(vx_log)
    yaw_arr = np.asarray(yaw_log)
    qpos_arr = np.vstack(qpos_log)
    qvel_arr = np.vstack(qvel_log)
    qdes_arr = np.vstack(qdes_log)
    torque_arr = np.vstack(torque_log)
    mode_arr = np.asarray(mode_log, dtype=np.int8)
    stride_arr = np.asarray(stride_log)
    bias_arr = np.asarray(bias_log)

    # Evaluate the last two seconds before the stop command, after the stride
    # feedback has approached its steady value.
    active_mask = (t >= stop_time - 2.0) & (t < stop_time)
    if np.any(active_mask):
        active_vx = vx_arr[active_mask]
        speed_error = active_vx - command_mps
        mean_speed = float(np.mean(active_vx))
        mae = float(np.mean(np.abs(speed_error)))
        rmse = float(np.sqrt(np.mean(speed_error**2)))
        active_cos_tilt = 1.0 - 2.0 * (
            qpos_arr[active_mask, 4] ** 2 + qpos_arr[active_mask, 5] ** 2
        )
        max_tilt = float(np.degrees(np.arccos(np.clip(np.min(active_cos_tilt), -1.0, 1.0))))
        max_yaw = float(np.max(np.abs(np.degrees(np.unwrap(yaw_arr[active_mask])))))
        lateral = float(np.max(np.abs(qpos_arr[active_mask, 1] - start_y)))
    else:
        mean_speed = float("nan")
        mae = float("nan")
        rmse = float("nan")
        max_tilt = float("nan")
        max_yaw = float("nan")
        lateral = float("nan")

    stopped_mask = t >= stop_time + cfg.ramp_time
    if np.any(stopped_mask):
        end_idx = int(np.where(stopped_mask)[0][-1])
        travel_x = float(qpos_arr[end_idx, 0] - start_x)
    else:
        end_idx = len(t) - 1
        travel_x = float(qpos_arr[end_idx, 0] - start_x)

    final_height = float(qpos_arr[-1, 2])
    final_tilt = body_tilt_deg_from_qpos(qpos_arr[-1])
    final_speed = float(np.linalg.norm(qvel_arr[-1, :6]))
    final_bias = float(bias_arr[-1])
    completed = bool(
        not fell
        and final_height > 0.20
        and final_tilt < 5.0
        and final_speed < 0.05
    )

    metrics = EpisodeMetrics(
        controller="closed_loop" if feedback else "open_loop",
        feedback=feedback,
        command_mps=float(command_mps),
        completed=completed,
        fell=bool(fell),
        fall_time_s=float(data.time) if fell else 0.0,
        mean_speed_mps=mean_speed,
        speed_mae_mps=mae,
        speed_rmse_mps=rmse,
        travel_x_m=travel_x,
        lateral_deviation_m=lateral,
        max_tilt_deg=max_tilt,
        max_yaw_deg=max_yaw,
        final_height_m=final_height,
        final_tilt_deg=final_tilt,
        final_stop_speed_norm=final_speed,
        final_stride_bias_m=final_bias,
    )

    if telemetry_path is not None:
        telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            telemetry_path,
            time_s=t,
            qpos=qpos_arr,
            qvel=qvel_arr,
            q_desired=qdes_arr,
            torque=torque_arr,
            vx_body_mps=vx_arr,
            yaw_rad=yaw_arr,
            mode=mode_arr,
            stride_m=stride_arr,
            stride_bias_m=bias_arr,
        )
    return metrics


def body_tilt_deg_from_qpos(qpos: np.ndarray) -> float:
    w, x, y, _z = qpos[3:7]
    cos_tilt = np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)
    return float(np.degrees(np.arccos(float(cos_tilt))))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--speed", type=float, default=0.3)
    parser.add_argument("--period", type=float, default=0.40)
    parser.add_argument("--open-loop", action="store_true")
    parser.add_argument("--save", type=Path, default=None)
    args = parser.parse_args()
    result = run_episode(
        args.speed,
        feedback=not args.open_loop,
        period=args.period,
        telemetry_path=args.save,
    )
    for key, value in asdict(result).items():
        print(f"{key}: {value}")
