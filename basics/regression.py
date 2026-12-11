import random
import matplotlib.pyplot as plt
from numpy import log

# Defining the constants:
ITERATIONS = 50000
LR = 1e-4
EVAL_ITR = 100

random.seed(1337)

class LinearRegression:
    
    def __init__(
            self, 
            xs: list | None = None, 
            ys: list | None = None, 
            y0: float | None = None, 
            m0: float | None = None
            ):

        # Build xs, ys and n
        if xs is None or ys is None:
            self.xs, self.ys = self.build_dataset()
        else:
            self.xs, self.ys = xs, ys
        self.n = len(self.xs)

        # Build y0, m0
        if all([y0,m0]):
            self.m0, self.y0, self.lossi = y0, m0, []
        else:
            self.m0, self.y0, self.lossi = self.train_regression()
            self.lossi = []
        
        # Utility functions
        self.regres = lambda x: x*self.m0 + self.y0
        # (ax +b)**2 -> x*2(ax +b)

    def build_dataset(self) -> tuple[list, list]:
        # Building the dataset
        xtoy = lambda x: 0.4*x + random.randint(-50, 50) + 40
        xs: list = [i + random.randint(0, 5) for i in range(100)]
        ys: list = [xtoy(x) for x in xs]

        return xs, ys
          
    def train_regression(self):

        # Utility Functions
        regres = lambda x: x*m0 + y0
        getloss = lambda x, j: (regres(x) - self.ys[j])**2
        getdm0 = lambda x, j: 2*x*(regres(x) - self.ys[j])
        getdy0 = lambda x, j: 2*(regres(x) - self.ys[j])

        m0 = 0
        y0 = sum(self.ys) / self.n
        lossi = []

        for i in range(ITERATIONS):
            loss = sum(getloss(x, k) for k, x in enumerate(self.xs)) / self.n
            if i % EVAL_ITR == 0:
                    print(f"Iteration {i}, loss {loss}")
            dm0 = sum(getdm0(x, k) for k, x in enumerate(self.xs)) / self.n
            dy0 = sum(getdy0(x, k) for k, x in enumerate(self.xs)) / self.n
            m0 += -LR*dm0
            y0 += -LR*dy0

            lossi.append(loss)

        return m0, y0, lossi

    def get_stats(self):
        # Drawing conclusions
        meany = sum(self.ys) / self.n
        vary = sum([(y-meany)**2 for y in self.ys]) / self.n
        vardata = sum([(y-self.regres(x))**2 for x, y in zip(self.xs, self.ys)]) / self.n
        rsqr = (vary - vardata) / vary
        return rsqr

         
reg = LinearRegression()
print(reg.get_stats())

# Plotting the data
plt.scatter(reg.xs, reg.ys)
plt.plot(reg.xs, [reg.regres(x) for x in reg.xs])
plt.show()