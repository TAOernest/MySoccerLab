import pandas as pd

def transform_tracklab_output(raw_data):
    """
    Transforms raw TrackLab output data into the unified DataFrame format.

    This is a sample implementation assuming raw_data is a list of dictionaries,
    where each dictionary represents a detected object in a frame.

    Args:
        raw_data (list[dict]): A list of dictionaries with keys like 'frame_id',
                               'track_id', 'bbox_ltwh', 'team_name'.

    Returns:
        A pandas DataFrame that complies with the data contract.
    """
    if not raw_data:
        # Return an empty DataFrame with the correct columns if input is empty
        return pd.DataFrame(columns=['t', 'id', 'team', 'role', 'ball_x', 'ball_y', 'x', 'y'])

    records = []
    # Note: TrackLab does not provide ball coordinates directly.
    # We will assume it's not present and fill with NaN.
    # Also, 'role' is not a standard TrackLab output, so we'll use a placeholder.
    for item in raw_data:
        records.append({
            't': item.get('frame_id'),
            'id': item.get('track_id'),
            'team': item.get('team_name'),
            'role': 'player', # Placeholder
            'ball_x': None,   # Not available in TrackLab
            'ball_y': None,   # Not available in TrackLab
            'x': item.get('bbox_ltwh', [None, None, None, None])[0], # Assuming x is the left coordinate
            'y': item.get('bbox_ltwh', [None, None, None, None])[1]  # Assuming y is the top coordinate
        })

    return pd.DataFrame(records)
