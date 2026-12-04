import random
import matplotlib.pyplot as plt
from numpy import log

# Defining the constants:
ITERATIONS = 50000
LR = 1e-4
EVAL_ITR = 100

random.seed(1337)

# Building the dataset
xtoy = lambda x: 0.4*x + random.randint(-50, 50) + 40
getloss = lambda x, j: ((x*m0 + y0) - ys[j])**2
getdm0 = lambda x, j: 2*x*(x*m0 + y0 - ys[j])
getdy0 = lambda x, j: 2*(x*m0 + y0 - ys[j])
# (ax +b)**2 -> x*2(ax +b)
xs = [i + random.randint(0, 5) for i in range(100)]
n = len(xs)
ys = [xtoy(x) for x in xs]
lossi = []

y0 = sum(ys) / n
m0 = 0

for i in range(ITERATIONS):
    loss = sum(getloss(x, k) for k, x in enumerate(xs)) / n
    if i % EVAL_ITR == 0:
            print(f"Iteration {i}, loss {loss}")
    dm0 = sum(getdm0(x, k) for k, x in enumerate(xs)) / n
    dy0 = sum(getdy0(x, k) for k, x in enumerate(xs)) / n
    m0 += -LR*dm0
    y0 += -LR*dy0

    lossi.append(loss)


# Plotting the data
plt.scatter(xs, ys)
plt.plot(xs, [x*m0 + y0 for x in xs])
plt.show()