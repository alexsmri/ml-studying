from .DFHandler import DFHandler
from .Importer import load_dataframe
from .Visualizer import Visualizer

DECISION_COLS = {
    "acquisition_channel": "str",
    "preferred_language_supported": "bool",
    "onboarding_variant": "str",
    "tutorial_completed_d1_d3": "bool",
    "active_days_d1_d3": "int",
    "sessions_d1": "int",
    "sessions_d2": "int",
    "sessions_d3": "int",
    "session_minutes_d1_d3": "float",
    "last_active_day_d1_d3": "int",
    "rooms_visited_d1_d3": "int",
    "chat_messages_d1_d3": "int",
    "friends_added_d1_d3": "int",
    "avatar_customized_d1_d3": "bool",
    "crashes_d1_d3": "int",
    "avg_load_time_seconds_d1_d3": "float",
    "purchase_revenue_eur_d1_d3": "float"
}
TARGET_COL = "churn_d4_d10"

def main() -> None:
    df = load_dataframe()
    handler = DFHandler(df)
    vis = Visualizer(df)
    xs, ys = handler.iterrows(
        keyx="session_minutes_d1_d3",
        keyy="churn_d4_d10",
        operations=(None, None),
    )

    print(set([type(x) for x in xs]))

    print(df.columns)


if __name__ == "__main__":
    main()
