import pandas as pd

OPERATIONS_LOOKUP = {
    "sum": sum,
    "mean": lambda x: sum(x) / len(x),
    "max": max,
    "min": min,
}

class DFHandler:

    def __init__(self, df: pd.DataFrame):

        self.df = df

    def iterrows(self, keyx: str | list[str], keyy: str, operations=(None, None)):

        xs = []
        ys = []

        for (idx, _) in self.df.iterrows():
            xraw = self.df.loc[idx, keyx].tolist() #type:ignore
            yraw = self.df.loc[idx, keyy].tolist() #type:ignore
            xs.append(xraw)
            ys.append(yraw)

            if idx > 5000: #type:ignore
                break

        xops, yops = operations

        xs = xs if not xops else [OPERATIONS_LOOKUP[xops](x) for x in xs]
        ys = ys if not yops else [OPERATIONS_LOOKUP[yops](y) for y in ys]

        return xs, ys