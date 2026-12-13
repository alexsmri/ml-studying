import random
import matplotlib.pyplot as plt
from math import exp, log

THRESHOLD = 50
PROBABILITY = 0.9
ITERATIONS = 200
BATCH_SIZE = 100
EVAL_ITERATIONS = 20
LR = 0.5

random.seed(1337)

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
        self.lossi = []

        if y0 is None or m0 is None:
            self.y0, self.m0 = self.train()
        else:
            self.y0, self.m0 = y0, m0

        # Utility Functions
        self.regres = lambda x: 1/(1+exp(-(self._scalex(x)*self.m0 + self.y0)))
        self.getloss = lambda y, ypred: y*log(max(ypred, 1e-8))+(1-y)*log(1-min(ypred, 1-1e-8))

        return

    def train(self):

        y0 = sum(self.ys) / self.n
        m0 = 0

        regres = lambda x: x*m0 + y0
        yprob = lambda x: 1/(1+exp(-regres(x)))
        #getdydm0 = lambda x: x*exp(-regres(x))/(1+exp(-regres(x)))**2
        #getdydy0 = lambda x: exp(-regres(x))/(1+exp(-regres(x)))**2
        #getd = lambda dy: -1/BATCH_SIZE * sum((y/ypred - (1-y)/(1-ypred)) * dy(x) for x, y, ypred in zip(xs, ys, ypreds))

        for i in range(ITERATIONS):

            # Forward Pass
            xs, ys = self.get_batch(BATCH_SIZE)
            xs = [self._scalex(x) for x in xs]
            ypreds = [yprob(x) for x in xs]
            loss = -1/BATCH_SIZE*sum(self.getloss(y, ypred) for y, ypred in zip(ys, ypreds))

            if i % EVAL_ITERATIONS == 0:
                print(f"After {i} Iterations: Loss {loss:.8f}")

            # Backward Pass
            dm0 = -1/len(xs)*sum((y-p)*x for x, y, p in zip(xs, ys, ypreds))
            dy0 = -1/len(xs)*sum((y-p) for y, p in zip(ys, ypreds))

            m0 += -LR*dm0
            y0 += -LR*dy0
            self.lossi.append(loss)
        return y0, m0

    @staticmethod
    def _xtoy(x):
        if x >= THRESHOLD:
            y = 1 if random.random() <= PROBABILITY else 0
        else:
            y = 1 if random.random() <= 1-PROBABILITY else 0

        return y

    @staticmethod
    def _scalex(x: float) -> float:
        return (x-THRESHOLD) / 25.0

    def get_batch(self, batch_size) -> tuple[list[float], list[int]]:
        idx = random.sample(range(len(self.xs)), batch_size)
        xs, ys = [self.xs[i] for i in idx], [self.ys[i] for i in idx]
        return xs, ys
    
    def build_dataset(self) -> tuple[list[float], list[int]]:
        xs = [random.random() * 100 for _ in range(100)]
        ys = [self._xtoy(x) for x in xs]
        return xs, ys

    def get_stats(self):
        ymean = sum(self.ys) / len(self.ys)
        ypreds = [self.regres(x) for x in self.xs]
        lregres = sum(self.getloss(y, ypred) for y, ypred in zip(self.ys, ypreds))
        lnull = sum(self.getloss(y, ymean) for y in self.ys)
        D = 2*(lregres - lnull)
        return

m = LogisticRegression()

plt.figure("Training loss")
plt.plot(range(len(m.lossi)), m.lossi)

plt.figure("Logistic Regression")
plot_xs = sorted(m.xs)
plt.scatter(m.xs, m.ys)
plt.plot(plot_xs, [m.regres(x) for x in plot_xs])

plt.show()