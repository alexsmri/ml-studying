from .DFHandler import DFHandler
from .Importer import load_dataframe
from .Visualizer import Visualizer


def main() -> None:
    df = load_dataframe()
    handler = DFHandler(df)
    vis = Visualizer(df)
    xs, ys = handler.iterrows(
        keyx=["sessions_d1", "sessions_d2", "sessions_d3"],
        keyy="churn_d4_d10",
        operations=("sum", None),
    )
    vis.bubble_chart(xs, ys)


if __name__ == "__main__":
    main()
