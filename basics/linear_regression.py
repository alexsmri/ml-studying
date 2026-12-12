import random
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t, linregress

# Defining the constants:
ITERATIONS = 100000
LR = 1e-4
EVAL_ITR = 100

np.random.seed(1337)

class LinearRegression:
    def __init__(
            self, 
            xs: np.ndarray | None = None, 
            ys: np.ndarray | None = None, 
            beta: np.ndarray | None = None,
            ):

        # Build xs, ys and n
        if xs is None or ys is None:
            self.X, self.Y = self.build_dataset()
        else:
            self.X, self.Y = xs, ys
        self.n = len(self.X)

        # Build beta
        if beta is None:
            self.beta = self.train_regression()
        else:
            self.beta = beta
            
        # Utility functions
        self.predict = lambda x: np.dot(x,self.beta)
        self.predictions = np.dot(self.X, self.beta)
        # (ax +b)**2 -> x*2(ax +b)

    def build_dataset(self):
        # Building the dataset
        X_raw = np.random.uniform(0, 100, 50)
        X = np.column_stack((np.ones(len(X_raw)), X_raw))
        Y = 40 + 0.4*X_raw + np.random.uniform(-50, 50, 50)
        return X, Y
            
    def train_regression(self):
        ys = np.array(self.Y)
        beta = np.linalg.solve(self.X.T @ self.X, self.X.T @ ys)

        return beta

    def get_stats(self):
        residuals = self.predictions - self.Y
        varpred = np.mean(residuals**2)
        # Next step: Understand covariance
        pass


reg = LinearRegression()
print(reg.X.shape, reg.beta.shape)
print(reg.beta)
plt.scatter(reg.X[:, 1], reg.Y)
plt.plot(reg.X[:, 1], reg.predictions)
plt.show()
# r2, p = reg.get_stats()
# control = linregress(reg.xs, reg.ys)

# print(f"P-Values | Mine: {p:.10f}| Scipy: {control.pvalue:.10f}") #type:ignore

# # Plotting the data
# plt.scatter(reg.xs, reg.ys)
# plt.plot(reg.xs, [reg.regres(x) for x in reg.xs])
# plt.show()