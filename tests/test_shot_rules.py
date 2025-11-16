import pandas as pd
import pytest
import yaml
from src.event_detector.shot_detection.rules import detect_shots

@pytest.fixture
def mock_config_shot(tmp_path):
    config_data = {
        'event_detection': {'shot_acceleration_threshold': 10.0, 'fps': 25},
        'savgol_filter': {'window_length': 7, 'polyorder': 3},
        'field_geometry': {
            'goal_posts_A': [[-52.5, -3.66], [-52.5, 3.66]],
            'goal_posts_B': [[52.5, 3.66], [52.5, -3.66]]
        }
    }
    config_file = tmp_path / "test_config.yaml"
    with open(config_file, 'w') as f: yaml.dump(config_data, f)
    return str(config_file)

@pytest.fixture
def shot_scenario_df():
    """ A dataframe simulating a clear shot event towards goal. """
    data = []
    # Player 10 (Team A) has the ball, moves towards goal B
    for t in range(5):
        data.append({'t': t, 'id': 10, 'team': 'A', 'ball_x': 40 + t*0.5, 'ball_y': 0, 'stable_possessor_id': 10.0})
    # At t=5, possession is lost. Ball accelerates sharply towards goal B.
    data.append({'t': 5, 'id': 10, 'team': 'A', 'ball_x': 50, 'ball_y': 0.5, 'stable_possessor_id': None})
    # Ball continues towards goal
    for t in range(6, 10):
        data.append({'t': t, 'id': -1, 'team': '', 'ball_x': 50 + (t-5)*2, 'ball_y': 0.5, 'stable_possessor_id': None})
    return pd.DataFrame(data)

def test_detect_shots_with_savgol(shot_scenario_df, mock_config_shot):
    events = detect_shots(shot_scenario_df, config_path=mock_config_shot)
    assert len(events) == 1
    event = events[0]
    assert event['event_type'] == 'shot'
    assert event['t_start'] == 5
    assert event['actor_id'] == 10
    assert event['team'] == 'A'
