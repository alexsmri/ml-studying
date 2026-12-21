from collections.abc import Collection

import pandas as pd

class DecisionTree:

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def gini_impurity(self, class_counts: Collection[int]) -> float:
        total = sum(class_counts)
        if total == 0:
            return 0.0
        return 1 - sum((count / total) ** 2 for count in class_counts)

    def get_counts(self, xs, ys):
        pairs = set((x, y) for x, y in zip(xs, ys))
        counts = {p: 0 for p in sorted(pairs, key=lambda x: x[0])}

        for x, y in zip(xs, ys):
            counts[(x, y)] += 1

        return counts

    def get_logits(self, xs, ys, pivot) -> list[dict[int, int]]:
        below = {y: 0 for y in set(ys)}
        above = {y: 0 for y in set(ys)}

        for (x, y), count in self.get_counts(xs, ys).items():
            branch = below if x <= pivot else above
            branch[y] += count

        return [below, above]

    def get_rule(self, xs, ys, xtype: str) -> int | None:
        if xtype == "int":
            if len(xs) != len(ys):
                raise ValueError("xs and ys must contain the same number of rows")

            results = {}
            for pivot in sorted(set(xs))[:-1]:
                below, above = self.get_logits(xs, ys, pivot)
                n_below = sum(below.values())
                n_above = sum(above.values())
                results[pivot] = (
                    n_below * self.gini_impurity(below.values())
                    + n_above * self.gini_impurity(above.values())
                ) / (n_below + n_above)
            
            return min(results, key=lambda pivot: results[pivot], default=None)
        
        else:
            return None
