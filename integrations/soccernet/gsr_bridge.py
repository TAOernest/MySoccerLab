import pandas as pd

def transform_soccernet_gsr(raw_data):
    """
    Transforms raw SoccerNet game state reconstruction data into the unified DataFrame format.

    This is a sample implementation assuming raw_data is a dictionary where keys are frame numbers.
    Each frame contains lists of players and ball info.

    Args:
        raw_data (dict): A dictionary where keys are frame numbers as strings.

    Returns:
        A pandas DataFrame that complies with the data contract.
    """
    if not raw_data:
        # Return an empty DataFrame with the correct columns if input is empty
        return pd.DataFrame(columns=['t', 'id', 'team', 'role', 'ball_x', 'ball_y', 'x', 'y'])

    records = []
    for frame_t, frame_data in raw_data.items():
        t = int(frame_t)
        ball_info = frame_data.get('ball', {})
        ball_x = ball_info.get('position', [None, None])[0]
        ball_y = ball_info.get('position', [None, None])[1]

        for player in frame_data.get('players', []):
            records.append({
                't': t,
                'id': player.get('id'),
                'team': player.get('team'),
                'role': 'player', # SoccerNet GSR doesn't typically provide a role
                'ball_x': ball_x,
                'ball_y': ball_y,
                'x': player.get('position', [None, None])[0],
                'y': player.get('position', [None, None])[1]
            })

    return pd.DataFrame(records)
