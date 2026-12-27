"""Render the closed-loop 0.3 m/s trot directly to MP4 and GIF."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from run import RESULTS_DIR, load_simulation
from trot_controller import Go2TrotController, TrotConfig, body_tilt_deg, body_velocity


WIDTH = 640
HEIGHT = 360
FPS = 25
DURATION_S = 8.0
SPEED_MPS = 0.3
START_TIME_S = 0.5
STOP_TIME_S = 5.5


def get_font():
    for candidate in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, 18)
    return ImageFont.load_default()


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model, data = load_simulation()
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.ctrl[:] = 0.0
    controller = Go2TrotController(model, TrotConfig(feedback=True))

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = base_id
    camera.distance = 1.25
    camera.azimuth = 135.0
    camera.elevation = -18.0
    camera.lookat[:] = [0.0, 0.0, 0.22]

    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    font = get_font()
    frames = []
    step_count = 0
    render_every_steps = int(round(1.0 / (FPS * model.opt.timestep)))
    started = False
    stop_requested = False

    try:
        while data.time < DURATION_S - 1e-12:
            if not started and data.time >= START_TIME_S:
                controller.start(SPEED_MPS)
                started = True
            if started and not stop_requested and data.time >= STOP_TIME_S:
                controller.stop()
                stop_requested = True

            _q_des, torque, info = controller.update(data)
            data.ctrl[:] = torque
            mujoco.mj_step(model, data)
            step_count += 1

            if step_count % render_every_steps == 0:
                renderer.update_scene(data, camera=camera)
                frame = renderer.render().copy()
                image = Image.fromarray(frame)
                draw = ImageDraw.Draw(image)
                vx, _vy, _vz = body_velocity(model, data)
                tilt = body_tilt_deg(data)
                mode = info["mode"].upper()
                line1 = f"Unitree Go2 | {mode} | t={data.time:4.2f} s"
                line2 = f"command={SPEED_MPS:.2f} m/s  body_vx={vx:+.3f} m/s  tilt={tilt:.2f} deg"
                draw.rectangle((8, 8, 575, 62), fill=(10, 18, 25))
                draw.text((16, 10), line1, fill=(255, 255, 255), font=font)
                draw.text((16, 36), line2, fill=(160, 220, 255), font=font)
                frames.append(np.asarray(image))
    finally:
        renderer.close()

    mp4_path = RESULTS_DIR / "go2_trot_demo.mp4"
    writer = imageio.get_writer(
        mp4_path,
        fps=FPS,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=1,
    )
    for frame in frames:
        writer.append_data(frame)
    writer.close()

    gif_path = RESULTS_DIR / "go2_trot_demo.gif"
    gif_frames = [
        Image.fromarray(frame).resize((480, 270), Image.Resampling.LANCZOS)
        for frame in frames[::2]
    ]
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=80,
        loop=0,
        optimize=True,
    )
    print(f"saved: {mp4_path} ({mp4_path.stat().st_size / 1024:.1f} KB)")
    print(f"saved: {gif_path} ({gif_path.stat().st_size / 1024:.1f} KB)")
    print(f"frames: {len(frames)}, fps: {FPS}")


if __name__ == "__main__":
    main()
