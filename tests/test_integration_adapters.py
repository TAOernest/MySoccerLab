import pandas as pd
import pytest

from integrations.soccernet.gsr_bridge import transform_soccernet_gsr
from integrations.tracklab.adapter import transform_tracklab_output

@pytest.fixture
def contract_columns():
    """Provides the list of columns defined in the data contract."""
    return ['t', 'id', 'team', 'role', 'ball_x', 'ball_y', 'x', 'y']

@pytest.fixture
def mock_tracklab_data():
    """Provides a sample of raw TrackLab-like data."""
    return [
        {'frame_id': 0, 'track_id': 10, 'team_name': 'Team A', 'bbox_ltwh': [100, 200, 50, 150]},
        {'frame_id': 0, 'track_id': 20, 'team_name': 'Team B', 'bbox_ltwh': [300, 400, 50, 150]},
        {'frame_id': 1, 'track_id': 10, 'team_name': 'Team A', 'bbox_ltwh': [110, 210, 50, 150]},
    ]

@pytest.fixture
def mock_soccernet_data():
    """Provides a sample of raw SoccerNet-GSR-like data."""
    return {
        '0': {
            'players': [
                {'id': 5, 'team': 'Left', 'position': [50, 60]},
                {'id': 8, 'team': 'Right', 'position': [70, 80]},
            ],
            'ball': {'position': [55, 65]}
        },
        '1': {
            'players': [
                {'id': 5, 'team': 'Left', 'position': [52, 62]},
            ],
            'ball': {'position': [58, 68]}
        }
    }

def test_soccernet_gsr_bridge_transformation(mock_soccernet_data, contract_columns):
    """
    Tests that the SoccerNet-GSR bridge correctly transforms data.
    """
    df = transform_soccernet_gsr(mock_soccernet_data)

    assert list(df.columns) == contract_columns
    assert len(df) == 3
    assert df.iloc[0]['t'] == 0
    assert df.iloc[0]['id'] == 5
    assert df.iloc[0]['ball_x'] == 55
    assert df.iloc[2]['id'] == 5
    assert df.iloc[2]['ball_y'] == 68

def test_tracklab_adapter_transformation(mock_tracklab_data, contract_columns):
    """
    Tests that the TrackLab adapter correctly transforms data.
    """
    df = transform_tracklab_output(mock_tracklab_data)

    assert list(df.columns) == contract_columns
    assert len(df) == 3
    assert df.iloc[0]['t'] == 0
    assert df.iloc[0]['id'] == 10
    assert df.iloc[0]['x'] == 100
    assert pd.isna(df.iloc[0]['ball_x']) # Ball data is not in TrackLab output
    assert df.iloc[2]['team'] == 'Team A'
