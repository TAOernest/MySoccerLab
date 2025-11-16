import pandas as pd
import pytest
import yaml
from src.event_detector.pass_detection.rules import detect_passes

@pytest.fixture
def mock_config_pass(tmp_path):
    config_data = {
        'event_detection': {'pass_acceleration_threshold': 5.0, 'fps': 25},
        'savgol_filter': {'window_length': 7, 'polyorder': 3}
    }
    config_file = tmp_path / "test_config.yaml"
    with open(config_file, 'w') as f: yaml.dump(config_data, f)
    return str(config_file)

@pytest.fixture
def pass_scenario_df():
    """ A dataframe simulating a clear pass event. """
    data = []
    # Player 10 has the ball, moves slowly
    for t in range(5):
        data.append({'t': t, 'id': 10, 'team': 'A', 'ball_x': t*0.5, 'ball_y': 0, 'stable_possessor_id': 10.0})
    # At t=5, possession changes to player 12. Ball accelerates sharply.
    data.append({'t': 5, 'id': 12, 'team': 'A', 'ball_x': 5, 'ball_y': 1, 'stable_possessor_id': 12.0})
    # Player 12 now has the ball
    for t in range(6, 10):
        data.append({'t': t, 'id': 12, 'team': 'A', 'ball_x': 5 + (t-5)*0.5, 'ball_y': 1, 'stable_possessor_id': 12.0})
    return pd.DataFrame(data)

def test_detect_passes_with_savgol(pass_scenario_df, mock_config_pass):
    events = detect_passes(pass_scenario_df, config_path=mock_config_pass)
    assert len(events) == 1
    event = events[0]
    assert event['event_type'] == 'pass'
    assert event['t_start'] == 5
    assert event['actor_id'] == 10
    assert event['receiver_id'] == 12
