import pandas as pd
import matplotlib.pyplot as plt

class Visualizer:

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df
        
        pass

    def bubble_chart(self, xs, ys, size_key="freq", max_size=256):

        unique_pairs = set((x, y) for x, y in zip(xs, ys))

        size_lookup = {key: 1 for key in unique_pairs}

        if size_key == "freq":

            for x, y in zip(xs, ys):
                size_lookup[(x, y)] +=1


        sizes = [size_lookup[x, y] for x, y in zip(xs, ys)]
        sizes = [s * (max_size / max(sizes)) for s in sizes]
        
        plt.scatter(xs, ys, s=sizes)
        plt.show()
        
        return