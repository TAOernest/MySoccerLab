import pandas as pd
from src.event_detector.possess_smoothing.debouncer import add_stable_possession
from src.event_detector.pass_detection.rules import detect_passes
from src.event_detector.shot_detection.rules import detect_shots
from integrations.tracklab.adapter import transform_tracklab_output
import numpy as np

def create_full_scenario_raw_data():
    """Creates a mock raw data input that includes a pass and a shot."""
    data = [
        # Pass Event by Team A
        {'frame_id': 0, 'track_id': 10, 'team_name': 'A', 'bbox_ltwh': [0, 0, 1, 1]},
        {'frame_id': 1, 'track_id': 10, 'team_name': 'A', 'bbox_ltwh': [1, 1, 1, 1]},
        {'frame_id': 2, 'track_id': 10, 'team_name': 'A', 'bbox_ltwh': [2, 2, 1, 1]},
        {'frame_id': 3, 'track_id': 12, 'team_name': 'A', 'bbox_ltwh': [10, 10, 1, 1]},
        {'frame_id': 4, 'track_id': 12, 'team_name': 'A', 'bbox_ltwh': [11, 11, 1, 1]},

        # Shot Event by Team B
        {'frame_id': 10, 'track_id': 20, 'team_name': 'B', 'bbox_ltwh': [-40, 5, 1, 1]},
        {'frame_id': 11, 'track_id': 20, 'team_name': 'B', 'bbox_ltwh': [-41, 5, 1, 1]},
        {'frame_id': 12, 'track_id': 20, 'team_name': 'B', 'bbox_ltwh': [-50, 4.5, 1, 1]},
        {'frame_id': 13, 'track_id': -1, 'team_name': '', 'bbox_ltwh': [-51, 4, 1, 1]},
    ]
    return data

def main(output_path="events.csv"):
    """
    Main pipeline to run the event detection process.
    """
    print("Starting event detection pipeline...")

    # 1. Load and transform raw data
    raw_data = create_full_scenario_raw_data()
    df = transform_tracklab_output(raw_data)

    # Manually add ball data for this simulation
    # The ball is generally near the player, but moves sharply during events
    df['ball_x'] = df['x'] + np.random.uniform(-0.5, 0.5, size=len(df))
    df['ball_y'] = df['y'] + np.random.uniform(-0.5, 0.5, size=len(df))
    # Explicitly set ball position during events to ensure acceleration
    df.loc[df['t'] == 3, ['ball_x', 'ball_y']] = [8, 8]  # Pass
    df.loc[df['t'] == 12, ['ball_x', 'ball_y']] = [-52, 1] # Shot

    # 2. Add stable possession column
    df_with_possession = add_stable_possession(df)

    # 3. Detect events
    passes = detect_passes(df_with_possession)
    shots = detect_shots(df_with_possession)

    # 4. Combine, sort, and save events
    all_events = sorted(passes + shots, key=lambda x: x['t_start'])

    if all_events:
        events_df = pd.DataFrame(all_events)
        events_df.to_csv(output_path, index=False)
        print(f"Detected {len(all_events)} events:")
        print(events_df.to_string())
        print(f"\\nEvents saved to {output_path}")
    else:
        print("No events detected.")

if __name__ == "__main__":
    main()
