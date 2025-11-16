import pandas as pd
import numpy as np
import pytest
import yaml

from src.event_detector.possess_smoothing.debouncer import add_stable_possession

@pytest.fixture
def mock_config(tmp_path):
    """Creates a temporary mock config file for testing."""
    config_data = {
        'possession': {
            'enter_frames': 3,
            'exit_frames': 2,
            'max_dist': 2.0
        }
    }
    config_file = tmp_path / "test_config.yaml"
    with open(config_file, 'w') as f:
        yaml.dump(config_data, f)
    return str(config_file)

@pytest.fixture
def jitter_df():
    """
    Creates a mock DataFrame simulating possession jitter.
    - Player A (id=10) has possession.
    - Player B (id=20) briefly gets closer to the ball for a period SHORTER than exit_frames.
    - Player A regains clear possession.
    """
    frames = 20
    ball_pos = (0, 0)

    data = []
    # In this test, exit_frames=2, so a jitter of 1 should be ignored.
    jitter_start, jitter_end = 10, 10

    for t in range(frames):
        base_A = {'t': t, 'id': 10, 'team': 'A', 'role': 'player', 'ball_x': ball_pos[0], 'ball_y': ball_pos[1]}
        base_B = {'t': t, 'id': 20, 'team': 'B', 'role': 'player', 'ball_x': ball_pos[0], 'ball_y': ball_pos[1]}

        if jitter_start <= t <= jitter_end:
            player_A_pos = (0.5, 0.5); player_B_pos = (0.2, 0.2)
        else:
            player_A_pos = (0.1, 0.1); player_B_pos = (0.6, 0.6)

        base_A['x'], base_A['y'] = player_A_pos
        base_B['x'], base_B['y'] = player_B_pos

        data.extend([base_A, base_B])

    return pd.DataFrame(data)

def test_add_stable_possession_filters_jitter(jitter_df, mock_config):
    """
    Tests that the debouncer correctly filters out short-lived possession jitter.
    """
    result_df = add_stable_possession(jitter_df.copy(), config_path=mock_config)
    stable_possessors = result_df.groupby('t')['stable_possessor_id'].first()

    # Expected: Player 10 gains possession at t=2 and NEVER loses it, as the jitter (1 frame)
    # is less than exit_frames (2).
    assert all(stable_possessors.iloc[2:] == 10.0)
    assert 20.0 not in stable_possessors.values

def test_debouncer_handles_exit_condition_correctly(mock_config):
    """
    Tests that possession is correctly lost when the non-possession period
    is EXACTLY equal to exit_frames.
    """
    frames = 10
    ball_pos = (0, 0)
    data = []
    # exit_frames=2. Jitter period of 2 frames (t=5, t=6) should trigger exit.
    jitter_start, jitter_end = 5, 6

    for t in range(frames):
        base_A = {'t': t, 'id': 10, 'team': 'A', 'role': 'player', 'ball_x': ball_pos[0], 'ball_y': ball_pos[1]}
        base_B = {'t': t, 'id': 20, 'team': 'B', 'role': 'player', 'ball_x': ball_pos[0], 'ball_y': ball_pos[1]}

        if jitter_start <= t <= jitter_end:
            player_A_pos = (0.5, 0.5); player_B_pos = (0.2, 0.2)
        else:
            player_A_pos = (0.1, 0.1); player_B_pos = (0.6, 0.6)

        base_A['x'], base_A['y'] = player_A_pos
        base_B['x'], base_B['y'] = player_B_pos

        data.extend([base_A, base_B])

    df = pd.DataFrame(data)
    result_df = add_stable_possession(df.copy(), config_path=mock_config)
    stable_possessors = result_df.groupby('t')['stable_possessor_id'].first()

    # Expected:
    # t=0,1: None (entering)
    # t=2,3,4: 10.0 (stable)
    # t=5: 10.0 (miss_count=1)
    # t=6: None (miss_count=2, exit triggered)
    # t=7,8,9: None (player 10 needs to re-enter)

    assert stable_possessors.loc[4] == 10.0
    assert pd.isna(stable_possessors.loc[6])
