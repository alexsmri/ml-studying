import pandas as pd
from pathlib import Path

WORKING_DIR = Path().cwd()
print(WORKING_DIR)
CSV_PATH = WORKING_DIR.joinpath("assets/orbit/Orbit_Social_Game_Player_Data.csv")

df = pd.read_csv(
    CSV_PATH,
    parse_dates=["signup_date"]
)