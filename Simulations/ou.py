import matplotlib.pyplot as plt
import numpy as np

# Constants
theta = 1
mu = 5
sigma = 1.0
N = 100
x0 = 1
T = 10
dt = T / N

# Known solution
t = np.linspace(0, T, N + 1)
x = np.zeros(N + 1)
eul = np.zeros(N + 1)
mil = np.zeros(N + 1)
x[0] = x0
eul[0] = x0
mil[0] = x0

# Precomputed constants
ex = np.exp(-theta * dt)
std = sigma * np.sqrt((1 - np.exp(-2 * theta * dt)) / 2 * theta)
Z = np.random.standard_normal(N)

for i in range(N):
    x[i + 1] = mu + (x[i] - mu) * ex + std * Z[i]
    eul[i + 1] = eul[i] + theta * (mu - eul[i]) * dt + sigma * np.sqrt(dt) * Z[i]

idx = np.linspace(0, N, 100).astype(int)

fig, ax = plt.subplots()
ax.plot(t[idx], x[idx], label="Analytic solution")
ax.plot(t[idx], eul[idx], ":", label="Euler-Maruyama")
ax.set(xlim=(0, T), ylim=(0, 10))
ax.legend()
plt.show()

# Note that we should compute the Euler and Milstein approximation using the same Brownian noise
