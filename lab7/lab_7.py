import numpy as np

def generate_matrix(n):
    A = np.random.uniform(-1, 1, (n, n))

    for i in range(n):
        A[i, i] = np.sum(np.abs(A[i])) + abs(A[i, i]) + 1

    return A

def read_matrix(filename):
    return np.loadtxt(filename)

def read_vector(filename):
    return np.loadtxt(filename)

def matrix_vector_product(A, x):
    return A @ x

def vector_norm(x):
    return np.linalg.norm(x, ord=np.inf)

def matrix_norm(A):
    return np.linalg.norm(A, ord=np.inf)

def simple_iteration(A, b, x0, eps, max_iter=10000):
    alpha = 1 / matrix_norm(A)
    B = np.eye(len(b)) - alpha * A

    if matrix_norm(B) >= 1:
        raise ValueError("Не виконується достатня умова збіжності")

    x = x0.copy()

    for k in range(1, max_iter + 1):
        x_new = x + alpha * (b - matrix_vector_product(A, x))

        if vector_norm(x_new - x) < eps:
            return x_new, k

        x = x_new

    raise RuntimeError("Метод простої ітерації не збігся")

def jacobi(A, b, x0, eps, max_iter=10000):
    D = np.diag(A)
    R = A - np.diagflat(D)
    x = x0.copy()

    for k in range(1, max_iter + 1):
        x_new = (b - matrix_vector_product(R, x)) / D

        if vector_norm(x_new - x) < eps:
            return x_new, k

        x = x_new

    raise RuntimeError("Метод Якобі не збігся")

def seidel(A, b, x0, eps, max_iter=10000):
    n = len(b)
    x = x0.copy()

    for k in range(1, max_iter + 1):
        x_new = x.copy()

        for i in range(n):
            s1 = np.dot(A[i, :i], x_new[:i])
            s2 = np.dot(A[i, i + 1:], x[i + 1:])
            x_new[i] = (b[i] - s1 - s2) / A[i, i]

        if vector_norm(x_new - x) < eps:
            return x_new, k

        x = x_new

    raise RuntimeError("Метод Зейделя не збігся")

def main():
    n = 100
    eps = 1e-14

    A = generate_matrix(n)

    x_true = np.full(n, 2.5)
    b = matrix_vector_product(A, x_true)

    np.savetxt("matrix.txt", A, fmt="%.15f")
    np.savetxt("vector_b.txt", b, fmt="%.15f")

    A = read_matrix("matrix.txt")
    b = read_vector("vector_b.txt")

    x0 = np.ones(n)

    print("Ітераційні методи розв'язування СЛАР")
    print()
    print(f"Розмір матриці: {n} x {n}")
    print("Матрицю та вектор записано у файли")
    print(f"Задана точність: {eps}")
    print(f"Норма матриці: {matrix_norm(A):.6f}")
    print()

    methods = [
        ("Метод простої ітерації", simple_iteration),
        ("Метод Якобі", jacobi),
        ("Метод Зейделя", seidel)
    ]

    for name, method in methods:
        x, iterations = method(A, b, x0, eps)

        residual = vector_norm(b - matrix_vector_product(A, x))
        error = vector_norm(x - x_true)

        print(name)
        print(f"Кількість ітерацій: {iterations}")
        print(f"Норма нев'язки: {residual:.12e}")
        print(f"Похибка розв'язку: {error:.12e}")
        print(f"Перші 5 значень розв'язку: {x[:5]}")
        print()

if __name__ == "__main__":
    main()
