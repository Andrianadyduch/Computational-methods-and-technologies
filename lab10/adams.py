import numpy as np
import matplotlib.pyplot as plt

# Диференціальне рівняння
def f(x, y):
    return x + y

# Аналітичний розв'язок
def exact(x):
    return 2 * np.exp(x) - x - 1

# Метод Рунге-Кутта для початкового вузла
def rk4_step(x, y, h):
    k1 = f(x, y)
    k2 = f(x + h / 2, y + h * k1 / 2)
    k3 = f(x + h / 2, y + h * k2 / 2)
    k4 = f(x + h, y + h * k3)

    return y + h * (k1 + 2*k2 + 2*k3 + k4) / 6

# Метод прогнозу та корекції Адамса
def adams_step(x_prev, y_prev, x, y, h):

    # Прогноз
    predictor = y + h / 2 * (3 * f(x, y) - f(x_prev, y_prev))

    # Корекція
    corrector = predictor

    for _ in range(100):
        new_value = y + h / 2 * (f(x, y) + f(x + h, corrector))

        if abs(new_value - corrector) < 1e-12:
            corrector = new_value
            break

        corrector = new_value

    # Оцінка локальної похибки
    error = abs(corrector - predictor) / 6

    return predictor, corrector, error

# Метод Адамса зі сталим кроком
def adams_fixed(x0, y0, x_end, h):

    n = int(round((x_end - x0) / h))
    x = np.linspace(x0, x_end, n + 1)

    y = np.zeros(n + 1)
    predictions = np.full(n + 1, np.nan)
    estimated_errors = np.full(n + 1, np.nan)

    y[0] = y0

    # Початкове значення методом Рунге-Кутта
    y[1] = rk4_step(x[0], y[0], h)

    for i in range(1, n):

        predictor, corrector, error = adams_step(
            x[i-1], y[i-1],
            x[i], y[i], h
        )

        predictions[i+1] = predictor
        y[i+1] = corrector
        estimated_errors[i+1] = error

    return x, y, predictions, estimated_errors

# Автоматичний вибір кроку
def adams_adaptive(x0, y0, x_end, h, eps):

    x = x0
    y = y0

    xs = [x]
    ys = [y]
    steps = []
    errors = []

    previous = None

    while x < x_end - 1e-12:

        h = min(h, x_end - x)

        # Відновлення попереднього вузла
        # після зміни величини кроку
        if previous is not None and np.isclose(
            x - previous[0], h,
            rtol=1e-10, atol=1e-14
        ):
            x_prev, y_prev = previous
        else:
            x_prev = x - h
            y_prev = rk4_step(x, y, -h)

        predictor, corrector, error = adams_step(
            x_prev, y_prev, x, y, h
        )

        # Зменшення кроку
        if error > eps:
            h /= 2

            if h < 1e-12:
                raise RuntimeError("Занадто малий крок")

            continue

        # Прийняття результату
        previous = (x, y)

        x += h
        y = corrector

        xs.append(x)
        ys.append(y)
        steps.append(h)
        errors.append(error)

        # Збільшення кроку
        if error < eps / 8:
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
x, y, predictions, estimated_errors = adams_fixed(
    x0, y0, x_end, h
)

exact_values = exact(x)
actual_errors = np.abs(y - exact_values)
# Обчислення справжньої локальної похибки
local_errors = []

for i in range(1, len(x) - 1):
    _, corrected, _ = adams_step(
        x[i-1], exact(x[i-1]),
        x[i], exact(x[i]), h
    )

    local_errors.append(
        abs(corrected - exact(x[i+1]))
    )

local_errors = np.array(local_errors)

print("=" * 65)
print("МЕТОД ПРОГНОЗУ ТА КОРЕКЦІЇ АДАМСА")
print("=" * 65)

print("Рівняння: y' = x + y")
print("Початкова умова: y(0) = 1")
print("Точний розв'язок: y = 2*exp(x) - x - 1")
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
    label="Метод Адамса"
)

save_graph(
    "adams_solution.png",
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
    "adams_actual_error.png",
    "Похибка методу Адамса",
    "Похибка"
)

# Графік оцінки локальної похибки
plt.figure(figsize=(9, 6))

plt.plot(
    x[2:], estimated_errors[2:], "mo-",
    label="Оцінка локальної похибки"
)

plt.plot(
    x[2:], local_errors, "bo--",
    label="Справжня локальна похибка"
)

plt.axhline(
    eps, color="red", linestyle="--",
    label="Задана точність"
)

save_graph(
    "adams_estimated_error.png",
    "Оцінка похибки за прогнозом і корекцією",
    "Похибка"
)

# Перевірка оптимальності кроку
max_error = np.nanmax(estimated_errors)

print("\nПЕРЕВІРКА ОПТИМАЛЬНОСТІ КРОКУ")
print(f"Максимальна оцінка похибки: {max_error:.8e}")

if max_error > eps:
    print("Крок необхідно зменшити.")
elif max_error < eps / 8:
    print("Крок можна збільшити.")
else:
    print("Величина кроку задовольняє умову точності.")

optimal_h = h * (eps / max_error)**(1/3)

print(f"Орієнтовний необхідний крок: {optimal_h:.8f}")

# Розв'язання з автоматичним вибором кроку
xa, ya, ha, ea = adams_adaptive(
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
    "adams_adaptive_step.png",
    "Автоматичний вибір кроку методу Адамса",
    "h"
)

print("\nПершу частину завершено.")
