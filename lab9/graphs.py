import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-2.5, 2.5, 500)
y = np.linspace(-2.5, 2.5, 500)

X, Y = np.meshgrid(x, y)

F1 = X**2 + Y**2 - 4
F2 = X**2 - Y

plt.figure(figsize=(8, 6))

plt.contour(X, Y, F1, levels=[0], colors="blue")
plt.contour(X, Y, F2, levels=[0], colors="red")

plt.plot([], [], color="blue", label="x² + y² = 4")
plt.plot([], [], color="red", label="y = x²")

plt.scatter(1, 1.5, color="green",
            label="Початкове наближення")

plt.axhline(0, color="black", linewidth=0.5)
plt.axvline(0, color="black", linewidth=0.5)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Графіки системи нелінійних рівнянь")
plt.legend()
plt.grid()
plt.axis("equal")

plt.savefig("graphs.png", dpi=300)
plt.show()