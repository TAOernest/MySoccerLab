import pandas as pd
import numpy as np
import yaml
from src.event_detector.utils import add_ball_kinematics


def load_config(config_path="configs/default.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def detect_passes(df: pd.DataFrame, config_path="configs/default.yaml") -> list:
    """
    Detects pass events using a two-stage approach:
    1. Identify candidate frames based on possession change.
    2. Validate candidates by finding an acceleration peak within a physical window.
    """
    config = load_config(config_path)
    pass_accel_threshold = config["event_detection"]["pass_acceleration_threshold"]

    df_kinematics = add_ball_kinematics(df, config_path)

    # --- Step 1: Candidate frames: possession change between two players ---
    frame_df = (
        df_kinematics[["t", "stable_possessor_id"]]
        .drop_duplicates(subset="t")
        .sort_values("t")
        .reset_index(drop=True)
    )

    frame_df["prev_stable_possessor_id"] = frame_df["stable_possessor_id"].shift(1)

    pass_candidates = frame_df[
        frame_df["stable_possessor_id"].notna()
        & frame_df["prev_stable_possessor_id"].notna()
        & (frame_df["stable_possessor_id"] != frame_df["prev_stable_possessor_id"])
    ]

    events = []
    if pass_candidates.empty:
        return events

    t_min = df_kinematics["t"].min()
    t_max = df_kinematics["t"].max()

    w_pre_frames = 3
    w_post_frames = 8

    # --- Step 2: Validate each candidate in a window ---
    for _, row in pass_candidates.iterrows():
        t0 = int(row["t"])
        actor_id = int(row["prev_stable_possessor_id"])
        receiver_id = int(row["stable_possessor_id"])

        actor_info = df[df["id"] == actor_id]
        receiver_info = df[df["id"] == receiver_id]

        if actor_info.empty or receiver_info.empty:
            continue
        if actor_info["team"].iloc[0] != receiver_info["team"].iloc[0]:
            continue

        window_start = max(t_min, t0 - w_pre_frames)
        window_end = min(t_max, t0 + w_post_frames)

        window_df = df_kinematics[
            (df_kinematics["t"] >= window_start)
            & (df_kinematics["t"] <= window_end)
        ]
        if window_df.empty:
            continue

        accel_series = window_df["ball_acceleration"].dropna()
        if accel_series.empty:
            continue

        a_peak = float(accel_series.max())

        if a_peak < pass_accel_threshold:
            continue

        events.append({
            "t_start": t0,
            "event_type": "pass",
            "actor_id": actor_id,
            "receiver_id": receiver_id,
        })

    return events
