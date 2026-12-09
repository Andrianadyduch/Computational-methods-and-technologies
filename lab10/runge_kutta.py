import numpy as np
import matplotlib.pyplot as plt

# Диференціальне рівняння
def f(x, y):
    return x + y

# Аналітичний розв'язок
def exact(x):
    return 2 * np.exp(x) - x - 1

# Метод Рунге-Кутта четвертого порядку
def rk4_step(x, y, h):
    k1 = f(x, y)
    k2 = f(x + h / 2, y + h * k1 / 2)
    k3 = f(x + h / 2, y + h * k2 / 2)
    k4 = f(x + h, y + h * k3)

    return y + h / 6 * (k1 + 2*k2 + 2*k3 + k4)

# Метод зі сталим кроком
def rk4_fixed(x0, y0, x_end, h):

    n = int(round((x_end - x0) / h))

    x = np.linspace(x0, x_end, n + 1)
    y = np.zeros(n + 1)

    y[0] = y0

    for i in range(n):
        y[i+1] = rk4_step(x[i], y[i], h)

    return x, y

# Обчислення похибки за методом Рунге
def runge_error(x, y, h):

    # Один повний крок
    y_full = rk4_step(x, y, h)

    # Два половинні кроки
    y_half = rk4_step(x, y, h / 2)

    y_half = rk4_step(
        x + h / 2,
        y_half,
        h / 2
    )

    # Оцінка похибки повного кроку
    error = 16 / 15 * abs(y_half - y_full)

    return y_full, y_half, error

# Автоматичний вибір кроку
def rk4_adaptive(x0, y0, x_end, h, eps):

    x = x0
    y = y0

    xs = [x]
    ys = [y]
    steps = []
    errors = []

    while x < x_end - 1e-12:

        h = min(h, x_end - x)

        y_full, y_half, error = runge_error(
            x, y, h
        )

        # Зменшення кроку
        if error > eps:

            h /= 2

            if h < 1e-12:
                raise RuntimeError("Занадто малий крок")

            continue

        # Прийняття результату
        x += h
        y = y_full

        xs.append(x)
        ys.append(y)
        steps.append(h)
        errors.append(error)

        # Збільшення кроку
        if error < eps / 32:
            h *= 2

    return (
        np.array(xs),
        np.array(ys),
        np.array(steps),
        np.array(errors)
    )

# Збереження графіків
def save_graph(filename, title, ylabel):

    plt.xlabel("x")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

    print(f"Збережено: {filename}")

# Початкові параметри
x0 = 0.0
y0 = 1.0
x_end = 1.0
h = 0.1
eps = 1e-6

# Розв'язання зі сталим кроком
x, y = rk4_fixed(x0, y0, x_end, h)

exact_values = exact(x)
actual_errors = np.abs(y - exact_values)

print("=" * 65)
print("МЕТОД РУНГЕ-КУТТА ЧЕТВЕРТОГО ПОРЯДКУ")
print("=" * 65)

print("Рівняння: y' = x + y")
print("Початкова умова: y(0) = 1")
print(f"Величина кроку: {h}")
print(f"Задана точність: {eps:.1e}")

print("\nРЕЗУЛЬТАТИ ОБЧИСЛЕНЬ")

print(
    f"{'x':>6} {'Чисельний':>14} "
    f"{'Точний':>14} {'Похибка':>14}"
)

for i in range(len(x)):

    print(
        f"{x[i]:6.2f} "
        f"{y[i]:14.8f} "
        f"{exact_values[i]:14.8f} "
        f"{actual_errors[i]:14.6e}"
    )

print(f"\nМаксимальна похибка: {max(actual_errors):.8e}")

# Графік чисельного та точного розв'язків
plt.figure(figsize=(9, 6))

plt.plot(
    x, exact_values, "b-",
    label="Аналітичний розв'язок"
)

plt.plot(
    x, y, "ro--",
    label="Метод Рунге-Кутта"
)

save_graph(
    "rk4_solution.png",
    "Чисельний та аналітичний розв'язки",
    "y"
)

# Графік похибки відносно точного розв'язку
plt.figure(figsize=(9, 6))

plt.plot(
    x, actual_errors, "ro-",
    label="Абсолютна похибка"
)

save_graph(
    "rk4_actual_error.png",
    "Похибка методу Рунге-Кутта",
    "Похибка"
)

# Дослідження залежності похибки від кроку
step_values = [0.2, 0.1, 0.05, 0.025, 0.0125]
max_errors = []

print("\nЗАЛЕЖНІСТЬ ПОХИБКИ ВІД КРОКУ")
print(f"{'Крок':>10} {'Максимальна локальна похибка':>25}")

for step in step_values:

    xt, yt = rk4_fixed(
        x0, y0, x_end, step
    )

    error = max(
    abs(
        rk4_step(xt[i], exact(xt[i]), step)
        - exact(xt[i+1])
    )
    for i in range(len(xt) - 1)
)

    max_errors.append(error)

    print(f"{step:10.4f} {error:25.10e}")

# Графік залежності похибки від кроку
plt.figure(figsize=(9, 6))

plt.loglog(
    step_values, max_errors, "bo-",
    label="Експериментальна похибка"
)

reference = max_errors[0] * (
    np.array(step_values) / step_values[0]
)**5

plt.loglog(
    step_values, reference, "r--",
    label="Теоретична залежність O(h^5)"
)

plt.xlabel("Величина кроку h")
plt.ylabel("Максимальна локальна похибка")
plt.title("Залежність локальної похибки від величини кроку")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()
plt.savefig("rk4_error_dependence.png", dpi=300)
plt.close()

# Оцінка локальної похибки за методом Рунге
runge_errors = []

for i in range(len(x) - 1):

    _, _, error = runge_error(
        x[i], y[i], h
    )

    runge_errors.append(error)

runge_errors = np.array(runge_errors)
# Обчислення справжньої локальної похибки
local_errors = []

for i in range(len(x) - 1):
    numerical = rk4_step(x[i], exact(x[i]), h)

    local_errors.append(
        abs(numerical - exact(x[i+1]))
    )

local_errors = np.array(local_errors)

# Графік оцінки похибки
plt.figure(figsize=(9, 6))

plt.plot(
    x[1:], runge_errors, "mo-",
    label="Оцінка похибки за Рунге"
)

plt.plot(
    x[1:], local_errors, "bo--",
    label="Справжня локальна похибка"
)

plt.axhline(
    eps, color="red", linestyle="--",
    label="Задана точність"
)

save_graph(
    "rk4_runge_error.png",
    "Оцінка локальної похибки за методом Рунге",
    "Похибка"
)

# Перевірка оптимальності кроку
max_error = max(runge_errors)

print("\nПЕРЕВІРКА ОПТИМАЛЬНОСТІ КРОКУ")
print(f"Максимальна оцінка похибки: {max_error:.8e}")

if max_error > eps:
    print("Крок необхідно зменшити.")
elif max_error < eps / 32:
    print("Крок можна збільшити.")
else:
    print("Величина кроку задовольняє умову точності.")

optimal_h = h * (eps / max_error)**(1/5)

print(f"Орієнтовний необхідний крок: {optimal_h:.8f}")

# Автоматичний вибір кроку
xa, ya, ha, ea = rk4_adaptive(
    x0, y0, x_end, h, eps
)

print("\nАВТОМАТИЧНИЙ ВИБІР КРОКУ")
print(f"Кількість кроків: {len(ha)}")
print(f"Мінімальний крок: {min(ha):.8f}")
print(f"Максимальний крок: {max(ha):.8f}")
print(f"Чисельний розв'язок: {ya[-1]:.10f}")
print(f"Точний розв'язок: {exact(x_end):.10f}")
print(f"Кінцева похибка: {abs(ya[-1]-exact(x_end)):.8e}")
print(f"Максимальна локальна оцінка: {max(ea):.8e}")

# Графік автоматичної зміни кроку
plt.figure(figsize=(9, 6))

plt.stairs(
    ha, xa,
    baseline=None,
    color="green",
    label="Величина кроку"
)

plt.xlim(x0, x_end)

save_graph(
    "rk4_adaptive_step.png",
    "Автоматичний вибір кроку методу Рунге-Кутта",
    "h"
)

print("\nДругу частину завершено.")
