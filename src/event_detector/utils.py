import pandas as pd
import numpy as np
import yaml
from scipy.signal import savgol_filter

def load_config(config_path='configs/default.yaml'):
    """Loads the configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def add_ball_kinematics(df: pd.DataFrame, config_path='configs/default.yaml') -> pd.DataFrame:
    """
    Adds ball kinematics (velocity, acceleration) to the DataFrame using a Savitzky-Golay filter.
    """
    config = load_config(config_path)
    fps = config['event_detection']['fps']
    sg_config = config['savgol_filter']
    window_length = sg_config['window_length']
    polyorder = sg_config['polyorder']

    dt = 1.0 / fps

    df = df.sort_values('t').copy()

    # Ensure window_length is odd and less than the number of data points
    if window_length % 2 == 0:
        window_length += 1

    # --- Global Smoothing and Differentiation ---
    # We operate on the entire ball trajectory to respect the physics.
    ball_df = df[['t', 'ball_x', 'ball_y']].drop_duplicates(subset='t').set_index('t')

    # Pad the data at the boundaries to handle edge effects of the filter
    pad_len = window_length // 2
    padded_x = np.pad(ball_df['ball_x'], (pad_len, pad_len), 'reflect')
    padded_y = np.pad(ball_df['ball_y'], (pad_len, pad_len), 'reflect')

    # Apply Savitzky-Golay filter to get smoothed positions and derivatives
    # deriv=0: Smoothed position (rarely needed, but good practice)
    # deriv=1: Velocity
    # deriv=2: Acceleration

    if len(padded_x) > window_length:
        vx = savgol_filter(padded_x, window_length, polyorder, deriv=1, delta=dt)[pad_len:-pad_len]
        vy = savgol_filter(padded_y, window_length, polyorder, deriv=1, delta=dt)[pad_len:-pad_len]
        ax = savgol_filter(padded_x, window_length, polyorder, deriv=2, delta=dt)[pad_len:-pad_len]
        ay = savgol_filter(padded_y, window_length, polyorder, deriv=2, delta=dt)[pad_len:-pad_len]
    else:
        # If data is too short for the filter, return zeros
        vx, vy, ax, ay = (np.zeros(len(ball_df)) for _ in range(4))

    ball_df['vx'] = vx
    ball_df['vy'] = vy
    ball_df['ax'] = ax
    ball_df['ay'] = ay

    ball_df['ball_speed'] = np.sqrt(vx**2 + vy**2)
    ball_df['ball_acceleration'] = np.sqrt(ax**2 + ay**2)

    # Merge back into the original DataFrame
    cols_to_merge = ['t', 'ball_speed', 'ball_acceleration', 'vx', 'vy']
    df = pd.merge(df, ball_df.reset_index()[cols_to_merge], on='t', how='left')
    df.fillna(0, inplace=True)

    return df
