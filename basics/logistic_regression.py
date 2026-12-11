import random
import matplotlib.pyplot as plt
from math import exp

THRESHOLD = 50
PROBABILITY = 0.9

class LogisticRegression:

    def __init__(
            self, 
            xs: list | None = None, 
            ys: list | None = None, 
            y0: float | None = None, 
            m0: float | None = None
            ):

        if xs is None or ys is None:
            self.xs, self.ys = self.build_dataset()
        else:
            self.xs, self.ys = xs, ys
        
        self.n = len(self.xs)

        return

    def train(self):

        y0 = sum(self.ys) / self.n
        m0 = 0
        regres = lambda x: x*m0 + y0
        yprob = lambda x: 1/(1+exp(-regres(x)))
        pass

    def _xtoy(self, x):
        if x >= THRESHOLD:
            y = 1 if random.random() <= PROBABILITY else 0
        else:
            y = 1 if random.random() <= 1-PROBABILITY else 0

        return y
    
    def build_dataset(self):
        xs = [random.random() * 100 for _ in range(100)]
        ys = [self._xtoy(x) for x in xs]
        return xs, ys

m = LogisticRegression()