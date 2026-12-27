"""Reproduce the trot experiments and plots used in the report."""

from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np

from run import RESULTS_DIR, run_episode


SPEEDS = (0.2, 0.3, 0.4)


def save_summary(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def save_plots(summary_rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    for filename, label in (
        ("telemetry_open_loop_0p3.npz", "open-loop stride"),
        ("telemetry_closed_loop_0p3.npz", "PI stride feedback"),
    ):
        log = np.load(RESULTS_DIR / filename)
        axes[0].plot(log["time_s"], log["vx_body_mps"], lw=1.2, label=label)
    axes[0].axhline(0.3, color="black", ls="--", lw=1, label="command 0.3 m/s")
    axes[0].set_xlabel("simulation time (s)")
    axes[0].set_ylabel("body forward speed (m/s)")
    axes[0].set_title("Velocity tracking at 0.3 m/s")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    for speed in SPEEDS:
        log = np.load(RESULTS_DIR / f"telemetry_closed_loop_{str(speed).replace('.', 'p')}.npz")
        axes[1].plot(log["qpos"][:, 0], log["qpos"][:, 1], lw=1.2, label=f"command {speed:.1f} m/s")
    axes[1].set_xlabel("world x (m)")
    axes[1].set_ylabel("world y (m)")
    axes[1].set_title("Closed-loop center-of-base paths")
    axes[1].axis("equal")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "trot_results.png")
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    saved_telemetry = []
    for feedback in (False, True):
        controller = "closed_loop" if feedback else "open_loop"
        for speed in SPEEDS:
            name = f"telemetry_{controller}_{str(speed).replace('.', 'p')}.npz"
            row = run_episode(
                speed,
                feedback=feedback,
                duration=8.0,
                start_time=0.5,
                stop_time=5.5,
                telemetry_path=RESULTS_DIR / name,
            )
            saved_telemetry.append(RESULTS_DIR / name)
            rows.append(row)
            print(
                f"{controller:11s} cmd={speed:.1f} completed={row.completed} "
                f"mean_v={row.mean_speed_mps:.4f} mae={row.speed_mae_mps:.4f} "
                f"distance={row.travel_x_m:.3f} max_tilt={row.max_tilt_deg:.3f} "
                f"max_yaw={row.max_yaw_deg:.3f} bias={row.final_stride_bias_m:.4f}"
            )
    save_summary(RESULTS_DIR / "summary.csv", rows)
    save_plots(rows)
    for path in saved_telemetry:
        print(f"saved: {path}")
    print(f"saved: {RESULTS_DIR / 'summary.csv'}")
    print(f"saved: {RESULTS_DIR / 'trot_results.png'}")


if __name__ == "__main__":
    main()
