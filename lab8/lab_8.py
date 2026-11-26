import math
import numpy as np
import matplotlib.pyplot as plt

EPS = 1e-10
H = 0.1

f = math.cos
df = lambda x: -math.sin(x)
d2f = lambda x: -math.cos(x)

x = np.append(np.arange(0, 2 * np.pi, H), 2 * np.pi)
y = np.cos(x)

np.savetxt("tabulation.txt", np.column_stack((x, y)),
           fmt="%.12f", header="x f(x)")

roots = [(x[i] + x[i + 1]) / 2
         for i in range(len(x) - 1)
         if y[i] * y[i + 1] < 0]

roots.sort(key=df, reverse=True)

def iterate(method, x0):
    x = x0

    for k in range(1, 10001):
        xn = method(x)

        if abs(f(xn)) < EPS and abs(xn - x) < EPS:
            return xn, k

        x = xn

    raise RuntimeError("Метод не збігся")

def simple_iteration(x0):
    alpha = -0.5 if df(x0) > 0 else 0.5
    return iterate(lambda x: x + alpha * f(x), x0)

def newton(x0):
    return iterate(lambda x: x - f(x) / df(x), x0)

def chebyshev(x0):
    return iterate(lambda x: x - f(x) / df(x)
                   - f(x)**2 * d2f(x) / (2 * df(x)**3), x0)

def secant(a, b):
    for k in range(1, 10001):
        c = b - f(b) * (b - a) / (f(b) - f(a))

        if abs(f(c)) < EPS and abs(c - b) < EPS:
            return c, k

        a, b = b, c

    raise RuntimeError("Метод не збігся")

def parabola(a, b, c):
    for k in range(1, 10001):
        h1, h2 = b - a, c - b
        d1 = (f(b) - f(a)) / h1
        d2 = (f(c) - f(b)) / h2

        A = (d2 - d1) / (h1 + h2)
        B = d2 + A * h2
        D = math.sqrt(B**2 - 4 * A * f(c))

        denominator = max([B + D, B - D], key=abs)
        xn = c - 2 * f(c) / denominator

        if abs(f(xn)) < EPS and abs(xn - c) < EPS:
            return xn, k

        a, b, c = b, c, xn

    raise RuntimeError("Метод не збігся")

def inverse_interpolation(a, b, c):
    for k in range(1, 10001):
        u, v, w = f(a), f(b), f(c)

        xn = (a * v * w / ((u - v) * (u - w))
              + b * u * w / ((v - u) * (v - w))
              + c * u * v / ((w - u) * (w - v)))

        if abs(f(xn)) < EPS and abs(xn - c) < EPS:
            return xn, k

        a, b, c = b, c, xn

    raise RuntimeError("Метод не збігся")

print("ТРАНСЦЕНДЕНТНЕ РІВНЯННЯ: cos(x) = 0")

for i, x0 in enumerate(roots, 1):
    print(f"\nКорінь {i}. Початкове наближення: {x0:.2f}")

    methods = {
        "Проста ітерація": simple_iteration(x0),
        "Ньютон": newton(x0),
        "Чебишев": chebyshev(x0),
        "Хорди": secant(x0 - H, x0),
        "Параболи": parabola(x0 - H, x0 + H, x0),
        "Зворотна інтерполяція":
            inverse_interpolation(x0 - H, x0 + H, x0)
    }

    for name, (root, k) in methods.items():
        print(f"{name:25} {root:.12f}  Ітерацій: {k}")

np.savetxt("coefficients.txt", [1, 1, 1, 1], fmt="%d")

def read_coefficients(filename):
    return np.loadtxt(filename)

coef = read_coefficients("coefficients.txt")

def horner(coef, x):
    p = coef[0]

    for a in coef[1:]:
        p = p * x + a

    return p

def newton_horner(coef, x):
    for k in range(1, 10001):
        p, dp = coef[0], 0

        for a in coef[1:]:
            dp = dp * x + p
            p = p * x + a

        xn = x - p / dp

        if abs(horner(coef, xn)) < EPS and abs(xn - x) < EPS:
            return xn, k

        x = xn

    raise RuntimeError("Метод не збігся")

def lin_method(coef, p=0, q=0.81):
    for k in range(1, 10001):
        b = [coef[0], coef[1] - p * coef[0]]

        for a in coef[2:-2]:
            b.append(a - p * b[-1] - q * b[-2])

        qn = coef[-1] / b[-1]
        pn = (coef[-2] - qn * b[-2]) / b[-1]

        z1, z2 = np.roots([1, pn, qn])

        if (abs(pn - p) < EPS and abs(qn - q) < EPS
                and abs(horner(coef, z1)) < EPS
                and abs(horner(coef, z2)) < EPS):
            return z1, z2, k

        p, q = pn, qn

    raise RuntimeError("Метод Ліна не збігся")

print("\nАЛГЕБРАЇЧНЕ РІВНЯННЯ: x^3 + x^2 + x + 1 = 0")
print("Коефіцієнти:", coef)

root, k = newton_horner(coef, -1.5)
print(f"Ньютон-Горнер: {root:.12f}, ітерацій: {k}")

z1, z2, k = lin_method(coef)
print(f"Метод Ліна: {z1}, {z2}, ітерацій: {k}")

def graph(x, y, title, filename):
    plt.figure()
    plt.plot(x, y)
    plt.axhline(0, color="black")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title(title)
    plt.grid()
    plt.savefig(filename)
    plt.close()

graph(x, y, "f(x) = cos(x)", "function_graph.png")

t = np.linspace(-3, 3, 400)
graph(t, horner(coef, t), "P(x) = x³ + x² + x + 1",
      "polynomial_graph.png")