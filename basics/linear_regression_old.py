import random
from scipy.stats import t

# Defining the constants:
ITERATIONS = 100000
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
            self.y0, self.m0, self.lossi = y0, m0, []
        else:
            self.beta = self.train_regression()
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
        mean_y = sum(self.ys) / self.n
        mean_x = sum(self.xs) / self.n
        ss_x = sum((x-mean_x)**2 for x in self.xs)
        ss_data = sum((y-mean_y)**2 for y in self.ys)
        ss_fit = sum((y-self.regres(x))**2 for x, y in zip(self.xs, self.ys))

        pfit = 2 # (y-intercept, slope)
        pmean = 1 # (Only y-intercept)

        # Getting R^2 (Variation in ys explained by all parameters / Variation in ys)
        residual_var = ss_fit / (self.n - pfit)
        rsqr = (ss_data - ss_fit) / ss_data

        standard_error = (residual_var / ss_x)**0.5
        t_statistic = self.m0 / standard_error
        p_value = 2 * t.sf(abs(t_statistic), df=(self.n - pfit))
        return rsqr, p_value