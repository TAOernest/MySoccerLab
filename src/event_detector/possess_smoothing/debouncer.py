import pandas as pd
import numpy as np
import yaml

def load_config(config_path='configs/default.yaml'):
    """Loads the configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def add_stable_possession(df: pd.DataFrame, config_path='configs/default.yaml') -> pd.DataFrame:
    """
    Adds a 'stable_possessor_id' column to the DataFrame using a hysteresis algorithm.

    Args:
        df: The input DataFrame with columns {'t', 'id', 'x', 'y', 'ball_x', 'ball_y'}.
        config_path: Path to the configuration YAML file.

    Returns:
        The original DataFrame with an added 'stable_possessor_id' column.
    """
    config = load_config(config_path)['possession']
    enter_frames = config['enter_frames']
    exit_frames = config['exit_frames']
    max_dist = config['max_dist']

    # Step 1: Calculate raw possessor for each frame
    df['dist_to_ball'] = np.sqrt((df['x'] - df['ball_x'])**2 + (df['y'] - df['ball_y'])**2)

    min_dist_idx = df.loc[df['dist_to_ball'] <= max_dist].groupby('t')['dist_to_ball'].idxmin()
    raw_possessor = df.loc[min_dist_idx, ['t', 'id']].set_index('t').rename(columns={'id': 'raw_possessor_id'})

    frame_df = pd.DataFrame(df['t'].unique(), columns=['t']).sort_values('t').set_index('t')
    frame_df = frame_df.join(raw_possessor).fillna({'raw_possessor_id': -1}).astype({'raw_possessor_id': int})

    # Step 2: Apply hysteresis smoothing
    stable_possessor_series = []

    current_stable_player = -1
    candidate_player = -1
    candidate_streak = 0
    stable_player_miss_count = 0

    for t, row in frame_df.iterrows():
        raw_id = row['raw_possessor_id']

        # Update candidate streak
        if raw_id == candidate_player:
            candidate_streak += 1
        else:
            candidate_player = raw_id
            candidate_streak = 1

        # Update stable player miss count
        if raw_id != current_stable_player:
            stable_player_miss_count += 1
        else:
            stable_player_miss_count = 0

        # State transitions
        if current_stable_player != -1 and stable_player_miss_count >= exit_frames:
            current_stable_player = -1

        if candidate_player != -1 and candidate_streak >= enter_frames:
            current_stable_player = candidate_player

        stable_possessor_series.append(current_stable_player if current_stable_player != -1 else np.nan)

    frame_df['stable_possessor_id'] = stable_possessor_series

    # Merge the stable possessor ID back to the original DataFrame
    df = df.merge(frame_df[['stable_possessor_id']], on='t', how='left')
    df = df.drop(columns=['dist_to_ball'])

    return df
