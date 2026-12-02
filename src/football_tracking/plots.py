"""Sanity-check plots. Look at the data before trusting any metric built on it."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no window needed (works on servers too)
import matplotlib.pyplot as plt
import pandas as pd
from mplsoccer import Pitch


def plot_frame(
    positions: pd.DataFrame,
    frames: pd.DataFrame,
    period_id: int,
    frame_id: int,
    pitch_length: float,
    pitch_width: float,
    out_path: Path,
    title: str = "",
) -> Path:
    """Draw every player and the ball for one frame.

    What to check: home (blue) should attack to the RIGHT in both halves,
    because of the STATIC_HOME_AWAY orientation chosen in parse.py.
    """
    pitch = Pitch(
        pitch_type="custom", pitch_length=pitch_length, pitch_width=pitch_width,
        # our coordinates are centred on the centre spot; mplsoccer's custom
        # pitch starts at the corner, so we shift by half the dimensions below
    )
    fig, ax = pitch.draw(figsize=(10, 7))
    dx, dy = pitch_length / 2, pitch_width / 2

    snap = positions[(positions["period_id"] == period_id) & (positions["frame_id"] == frame_id)]
    colours = {"home": "#1f5fbf", "away": "#d62728"}
    for team, pts in snap.groupby("team"):
        pitch.scatter(pts["x"] + dx, pts["y"] + dy, ax=ax, s=180, c=colours[team],
                      edgecolors="white", zorder=3, label=team)
        if {"vx", "vy"} <= set(pts.columns):  # draw 1-second velocity arrows
            pitch.arrows(pts["x"] + dx, pts["y"] + dy, pts["x"] + pts["vx"] + dx,
                         pts["y"] + pts["vy"] + dy, ax=ax, color=colours[team],
                         width=1.5, headwidth=4, zorder=2)

    ball = frames[(frames["period_id"] == period_id) & (frames["frame_id"] == frame_id)]
    if not ball.empty:
        pitch.scatter(ball["ball_x"] + dx, ball["ball_y"] + dy, ax=ax, s=60, c="black",
                      edgecolors="white", zorder=4, label="ball")

    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(title or f"period {period_id}, frame {frame_id}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path
