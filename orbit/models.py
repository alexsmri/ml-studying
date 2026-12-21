import pandas as pd
from math import exp

class DecisionTree:

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.split_steps = 0.05
        return

    def softmax(self, logits: list[int | float]):
        probs = [l - max(logits) for l in logits]
        probs = [exp(p) for p in probs]
        probs = [p / sum(probs) for p in probs]
        return probs
    
    def gini_impurity(self, logits: list[int | float]):
        probs = self.softmax(logits=logits)
        return 1 - sum(p**2 for p in probs)

    def get_counts(self, xs, ys):
        pairs = set((x, y) for x, y in zip(xs, ys))
        counts = {p: 0 for p in sorted(pairs, key=lambda x: x[0])}

        for x, y in zip(xs, ys):
            counts[(x, y)] += 1

        return counts

    def get_logits(self, xs, ys, pivot) -> list[dict]:

        counts = self.get_counts(xs, ys)
        below = {k: v for k, v in counts.items() if k[0] <= pivot}
        above = {k: v for k, v in counts.items() if k[0] > pivot}

        out = []
        for dic in [below, above]:
            
            vcounts = {}
            for (_, y), count in dic.items():
                vcounts[y] += count

            out.append(vcounts)

        return out

    
    def get_rule(self, xs, ys, xtype: str):

        if xtype == "int":
            rangex = max(xs) - min(xs)
            step = 1 if rangex < 100 else int(self.split_steps*rangex)

            results = {}

            for i in range(rangex//step):
                pivot = min(xs) + i*step
                logits_below, logits_above = self.get_logits(xs, ys, pivot)
                gb = self.gini_impurity(logits_below.values()) #type:ignore
                ga = self.gini_impurity(logits_above.values()) #type:ignore
                n = sum([sum(l.values()) for l in [logits_above, logits_below]])
                gini = sum(logits_below.values())/n * gb + sum(logits_above.values())/n * ga

                results[pivot] = gini

            return min(results.keys(), key=lambda x: results[x])