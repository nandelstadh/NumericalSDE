import matplotlib.pyplot as plt
import numpy as np

# Constants
mu = 0.05
sigma = 0.5
N = 10
x0 = 5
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
Z = np.random.standard_normal(N)
W = Z * np.sqrt(dt)
B = np.cumsum(W)
B = np.insert(B, 0, 0)

for i in range(N):
    x[i + 1] = x0 * np.exp((mu - 0.5 * sigma**2) * t[i + 1] + sigma * B[i + 1])
    eul[i + 1] = eul[i] + mu * eul[i] * dt + sigma * eul[i] * W[i]
    mil[i + 1] = (
        mil[i]
        + mu * mil[i] * dt
        + sigma * mil[i] * W[i]
        + 0.5 * sigma**2 * (W[i] ** 2 - dt)
    )

idx = np.linspace(0, N, 10).astype(int)

fig, ax = plt.subplots()
ax.plot(t[idx], x[idx], label="Analytic solution")
ax.plot(t[idx], eul[idx], ":", label="Euler-Maruyama")
ax.plot(t[idx], mil[idx], ":", label="Milstein")
ax.set(xlim=(0, T), ylim=(0, 10))
ax.legend()
plt.show()

# Note that we should compute the Euler and Milstein approximation using the same Brownian noise
