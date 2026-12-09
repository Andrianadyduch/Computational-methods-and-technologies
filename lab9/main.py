import numpy as np
import matplotlib.pyplot as plt

# Досліджуючий пошук
def exploratory_search(f, point, steps, beta,
                       eps_x, reduce_steps=True):

    base = point.copy()
    current = point.copy()

    for i in range(len(current)):
        while steps[i] >= eps_x:

            current[i] = base[i] + steps[i]

            if f(current) < f(base):
                break

            current[i] = base[i] - steps[i]

            if f(current) < f(base):
                break

            current[i] = base[i]

            if reduce_steps:
                steps[i] /= beta
            else:
                break

    return current

# Метод Хука-Дживса
def hooke_jeeves(f, x0, step=0.5, alpha=2.0,
                 beta=2.0, eps_x=1e-6, eps_f=1e-10,
                 max_iter=100000):

    base = np.array(x0, dtype=float)
    initial_steps = np.full(len(base), step, dtype=float)

    trajectory = [base.copy()]
    iterations = 0

    while iterations < max_iter:

        steps = initial_steps.copy()
        iterations += 1

        # Досліджуючий пошук
        current = exploratory_search(
            f, base, steps, beta, eps_x, True
        )

        if np.array_equal(current, base):
            break

        trajectory.append(current.copy())

        # Перевірка критеріїв завершення
        if (np.linalg.norm(steps) < eps_x
                and abs(f(current) - f(base)) < eps_f):
            base = current.copy()
            break

        # Пошук за зразком
        while iterations < max_iter:
            iterations += 1

            pattern = current + alpha * (current - base)

            pattern_steps = initial_steps.copy()

            new_point = exploratory_search(
                f, pattern, pattern_steps,
                beta, eps_x, False
            )

            if f(new_point) < f(current):
                base = current.copy()
                current = new_point.copy()
                trajectory.append(current.copy())
            else:
                break

        base = current.copy()

    return base, f(base), trajectory, iterations

# Функція Розенброка
def rosenbrock(point):
    x, y = point
    return 100 * (y - x**2)**2 + (1 - x)**2

# Система нелінійних рівнянь
def f1(x, y):
    return x**2 + y**2 - 4

def f2(x, y):
    return x**2 - y

# Цільова функція системи
def objective(point):
    x, y = point
    return f1(x, y)**2 + f2(x, y)**2

# Параметри методу
alpha = 2.0
beta = 2.0
step = 0.5
eps_x = 1e-6
eps_f = 1e-10

# Тестування на функції Розенброка
print("=" * 55)
print("ТЕСТУВАННЯ НА ФУНКЦІЇ РОЗЕНБРОКА")
print("=" * 55)

r_min, r_value, r_path, r_iter = hooke_jeeves(
    rosenbrock,
    [-1.2, 0.0],
    step, alpha, beta, eps_x, eps_f
)

print("Початкове наближення: (-1.2; 0.0)")
print(f"x = {r_min[0]:.8f}")
print(f"y = {r_min[1]:.8f}")
print(f"Значення функції: {r_value:.12e}")
print(f"Кількість ітерацій: {r_iter}")
print(f"Кількість кроків спуску: {len(r_path) - 1}")

# Розв'язання системи нелінійних рівнянь
print("\n" + "=" * 55)
print("РОЗВ'ЯЗАННЯ СИСТЕМИ НЕЛІНІЙНИХ РІВНЯНЬ")
print("=" * 55)

minimum, value, trajectory, iterations = hooke_jeeves(
    objective,
    [1.0, 1.5],
    step, alpha, beta, eps_x, eps_f
)

x, y = minimum

print("Початкове наближення: (1.0; 1.5)")
print(f"Початковий крок: {step}")
print(f"Коефіцієнт alpha: {alpha}")
print(f"Коефіцієнт beta: {beta}")
print(f"Точність eps_x: {eps_x}")
print(f"Точність eps_f: {eps_f}")

print("\nОтриманий розв'язок:")
print(f"x = {x:.8f}")
print(f"y = {y:.8f}")
print(f"Значення цільової функції: {value:.12e}")

print("\nПеревірка розв'язку:")
print(f"f1(x, y) = {f1(x, y):.12e}")
print(f"f2(x, y) = {f2(x, y):.12e}")

print(f"\nКількість ітерацій: {iterations}")
print(f"Кількість кроків спуску: {len(trajectory) - 1}")

# Запис траєкторії спуску у файл
with open("trajectory.txt", "w", encoding="utf-8") as file:
    file.write("ТРАЄКТОРІЯ СПУСКУ\n")
    file.write("Крок\t x\t\t y\t\t F(x, y)\n")

    for i, point in enumerate(trajectory):
        file.write(
            f"{i}\t{point[0]:.8f}\t"
            f"{point[1]:.8f}\t"
            f"{objective(point):.12e}\n"
        )

print("\nТраєкторію збережено у trajectory.txt")

# Побудова графіка траєкторії спуску
path = np.array(trajectory)

x_grid = np.linspace(0.5, 1.8, 500)
y_grid = np.linspace(0.8, 2.2, 500)

X, Y = np.meshgrid(x_grid, y_grid)

Z = (X**2 + Y**2 - 4)**2 + (X**2 - Y)**2

plt.figure(figsize=(9, 7))

plt.contour(
    X, Y, Z,
    levels=np.logspace(-8, 2, 25),
    cmap="viridis"
)

plt.plot(
    path[:, 0], path[:, 1],
    "ro-", markersize=3,
    label="Траєкторія спуску"
)

plt.scatter(
    path[0, 0], path[0, 1],
    color="blue", s=80,
    label="Початкова точка"
)

plt.scatter(
    x, y,
    color="green", s=80,
    label="Отриманий розв'язок"
)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Траєкторія спуску методом Хука-Дживса")
plt.legend()
plt.grid()
plt.tight_layout()

plt.savefig("trajectory.png", dpi=300)

print("Графік збережено у trajectory.png")

plt.show()