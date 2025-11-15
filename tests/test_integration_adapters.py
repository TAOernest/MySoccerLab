import pandas as pd
import pytest

from integrations.soccernet.gsr_bridge import transform_soccernet_gsr
from integrations.tracklab.adapter import transform_tracklab_output

@pytest.fixture
def contract_columns():
    """Provides the list of columns defined in the data contract."""
    return ['t', 'id', 'team', 'role', 'ball_x', 'ball_y', 'x', 'y']

def test_soccernet_gsr_bridge_contract(contract_columns):
    """
    Tests that the SoccerNet-GSR bridge output DataFrame complies with the data contract.
    """
    # Create a mock raw input. The content doesn't matter for this test.
    mock_raw_data = {}

    # Get the transformed DataFrame
    df = transform_soccernet_gsr(mock_raw_data)

    # Assert that the DataFrame columns match the contract
    assert list(df.columns) == contract_columns

def test_tracklab_adapter_contract(contract_columns):
    """
    Tests that the TrackLab adapter output DataFrame complies with the data contract.
    """
    # Create a mock raw input. The content doesn't matter for this test.
    mock_raw_data = {}

    # Get the transformed DataFrame
    df = transform_tracklab_output(mock_raw_data)

    # Assert that the DataFrame columns match the contract
    assert list(df.columns) == contract_columns
