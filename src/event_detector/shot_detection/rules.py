import pandas as pd
import numpy as np
import yaml
from src.event_detector.utils import add_ball_kinematics


def load_config(config_path: str = "configs/default.yaml") -> dict:
    """Load YAML config."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_goal_center(team_attacking: str, config: dict) -> np.ndarray:
    """
    Return the centre point of the goal that the given team is attacking.
    Team A attacks goal_posts_B; team B attacks goal_posts_A.
    """
    opp_goal_key = "goal_posts_B" if team_attacking == "A" else "goal_posts_A"
    goal_posts = np.asarray(config["field_geometry"][opp_goal_key], dtype=float)
    return goal_posts.mean(axis=0)  # (x, y)


def detect_shots(df: pd.DataFrame, config_path: str = "configs/default.yaml") -> list[dict]:
    """
    Detect shot events using a two-stage pattern:

    1) From the ORIGINAL df (保留 NaN)，找到 possession 由“有人 -> NaN”的边界帧，作为候选射门时刻 t0。
    2) 在 t0 周围的时间窗内（用 add_ball_kinematics 生成的 kinematics），
       找到第一个“加速度 >= 阈值”的帧，并检查该帧球速方向是否朝向对方球门。
    """
    config = load_config(config_path)
    shot_accel_threshold: float = config["event_detection"]["shot_acceleration_threshold"]

    # ---- 1. 全局运动学：只为速度 / 加速度服务 ----
    # 注意：add_ball_kinematics 会对自己的 df 副本 fillna(0)，
    # 所以我们后面所有 possession 逻辑必须基于原始 df，而不是这个 df_kin。
    df_kin = add_ball_kinematics(df, config_path)

    # ---- 2. 候选 t0：必须用“原始 df”的 stable_possessor_id（保留 NaN） ----
    frame_df = (
        df[["t", "stable_possessor_id"]]
        .drop_duplicates(subset="t")
        .sort_values("t")
        .reset_index(drop=True)
    )
    frame_df["prev_stable_possessor_id"] = frame_df["stable_possessor_id"].shift(1)

    # 射门候选：从“有控球者 -> NaN（无人控球）”
    shot_candidates = frame_df[
        frame_df["stable_possessor_id"].isna()
        & frame_df["prev_stable_possessor_id"].notna()
    ]

    events: list[dict] = []
    if shot_candidates.empty:
        return events

    # 时间窗参数（可以根据需要调）
    w_pre_frames = 3   # t0 前看几帧
    w_post_frames = 8  # t0 后看几帧

    t_min = df_kin["t"].min()
    t_max = df_kin["t"].max()

    # ---- 3. 对每个候选 t0 做窗口化检查 ----
    for _, row in shot_candidates.iterrows():
        # 一定要用 row["t"]，不要用 index
        t0 = int(row["t"])
        actor_id = int(row["prev_stable_possessor_id"])

        # 找出射门者的球队信息（仍然基于原始 df）
        actor_info = df[df["id"] == actor_id]
        if actor_info.empty:
            continue
        actor_team = actor_info["team"].iloc[0]

        # 构造时间窗
        window_start = max(t_min, t0 - w_pre_frames)
        window_end = min(t_max, t0 + w_post_frames)

        window_df = df_kin[
            (df_kin["t"] >= window_start) & (df_kin["t"] <= window_end)
        ]
        if window_df.empty:
            continue

        # 只看 t >= t0 的部分：出球之后的加速度才是“射门”的物理信号
        window_after = window_df[window_df["t"] >= t0]

        # 在窗口中找第一个加速度 >= threshold 的帧（而不是全窗口最大值）
        accel_series = window_after["ball_acceleration"]
        accel_mask = accel_series >= shot_accel_threshold
        if not accel_mask.any():
            # 这个候选在窗口内没有足够大的加速度峰，视为非射门
            continue

        candidate_frames = window_after[accel_mask].sort_values("t")
        peak_frame = candidate_frames.iloc[0]  # 最早的那个峰值帧

        # 再保险一下
        a_peak = float(peak_frame["ball_acceleration"])
        if a_peak < shot_accel_threshold:
            continue

        # ---- 4. 方向检查：球速是否朝向对方球门？ ----
        goal_center = get_goal_center(actor_team, config)

        ball_pos = peak_frame[["ball_x", "ball_y"]].to_numpy(dtype=float)
        ball_vel = peak_frame[["vx", "vy"]].to_numpy(dtype=float)

        # 速度为 0 就没法判断方向
        if np.linalg.norm(ball_vel) == 0.0:
            continue

        vector_to_goal = goal_center - ball_pos

        # 点积 > 0 说明球速与“指向球门的向量”夹角 < 90°，即朝球门方向
        if float(np.dot(ball_vel, vector_to_goal)) <= 0.0:
            continue

        # ---- 5. 通过所有规则，确认射门事件 ----
        events.append(
            {
                "t_start": t0,
                "event_type": "shot",
                "actor_id": actor_id,
                "team": actor_team,
            }
        )

    return events
