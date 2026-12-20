from pathlib import Path

import pandas as pd

CSV_PATH = (
    Path(__file__).resolve().parent.parent
    / "assets/orbit/Orbit_Social_Game_Player_Data.csv"
)


def load_dataframe() -> pd.DataFrame:
    return pd.read_csv(CSV_PATH, parse_dates=["signup_date"])
