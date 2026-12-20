from .DFHandler import DFHandler
from .Importer import load_dataframe
from .Visualizer import Visualizer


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
    vis.bubble_chart(xs, ys)


if __name__ == "__main__":
    main()
