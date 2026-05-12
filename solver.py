"""
Вычислительное ядро: разностная схема с весами для гиперболических уравнений
с запаздыванием. Содержит класс DelayPDESolver и вспомогательные функции для
визуализации и сохранения результатов.
"""

import numpy as np
import matplotlib.pyplot as plt
import csv

from pde_models import PDEModel  # для аннотации типа


class DelayPDESolver:
    """
    Решатель задачи:

        u_tt = a² u_xx + f(u, u_t(·)),   x ∈ [0, L], t ∈ [0, T]

    с начальными и граничными условиями, определяемыми моделью (PDEModel).

    Параметры:
        model : PDEModel
            Модель уравнения (кинк, антикинк и т.д.)
        s : float ∈ [0,1]
            Весовой коэффициент схемы.
            0 – явная схема "крест" (устойчивость требует a·Δ/h ≤ 1);
            >0 – неявная схема (устойчивость требует s > 1/(4(1-1/σ)), σ = Δ²/h²).
        L : float
            Длина пространственного отрезка.
        T : float
            Конечное время.
    """
    def __init__(self, model: PDEModel, s=0.5, L=10.0, T=10.0):
        self.model = model
        self.s = s
        self.L = L
        self.T = T

    def solve(self, N, M, verbose=False):
        """
        Выполняет численное решение на сетке из N узлов по x и M узлов по t.

        Возвращает:
            A : ndarray (M, N) – численное решение в узлах сетки
            h : float – шаг по пространству
            delta : float – шаг по времени
        """
        h = self.L / (N - 1)
        delta = self.T / (M - 1)
        A = np.zeros((M, N))

        # --- Начальный слой (t = 0) ---
        for j in range(N):
            x_j = j * h
            A[0, j] = self.model.initial_condition(x_j, 0.0)

        # --- Граничные условия на всех временах ---
        for k in range(M):
            t_k = k * delta
            A[k, 0] = self.model.exact_solution(0, t_k)
            A[k, N-1] = self.model.exact_solution(self.L, t_k)

        # --- Второй слой ---
        for j in range(1, N - 1):
            x_j = j * h
            u0 = A[0, j]
            ut0 = self.model.initial_derivative(x_j)
            A[1, j] = u0 + delta * ut0

        # --- Трёхдиагональная матрица C для внутренних узлов ---
        # Уравнение: (1+2r) u_j^{k+1} - r (u_{j-1}^{k+1} + u_{j+1}^{k+1}) = B_j
        C = np.zeros((N-2, N-2))
        # r = s * (a * Δ / h)^2 – коэффициент при пространственных разностях на новом слое
        r = self.s * (self.model.a * delta / h) ** 2
        for i in range(N-2):
            C[i, i] = 1.0 + 2.0 * r
            if i > 0:
                C[i, i-1] = -r
            if i < N-3:
                C[i, i+1] = -r

        # --- Основной цикл по времени ---
        for k in range(2, M):
            t_current = k * delta
            B = np.zeros(N-2)

            for j_idx, j in enumerate(range(1, N-1)):
                # Вторые разности на предыдущих слоях
                u_xx_prev = (A[k-2, j-1] - 2*A[k-2, j] + A[k-2, j+1]) / h**2
                u_xx_curr = (A[k-1, j-1] - 2*A[k-1, j] + A[k-1, j+1]) / h**2

                # Все известные члены: 2 u_j^k - u_j^{k-1} + Δ²[ (1-2s)a² u_xx^k + s a² u_xx^{k-1} ]
                rhs = (2.0 * A[k-1, j] - A[k-2, j] +
                       delta**2 * ((1.0 - 2.0*self.s) * self.model.a**2 * u_xx_curr +
                                   self.s * self.model.a**2 * u_xx_prev))

                # Нелинейный источник (с запаздыванием или без)
                if self.model.tau == 0.0:
                    source = self.model.source_term(A[k-1, j])
                else:
                    # Кусочно-линейная интерполяция предыстории
                    phi_delayed = self._get_delayed_value(t_current, delta, A, k-1, j)
                    source = self.model.delayed_source_term(phi_delayed)

                rhs += delta**2 * source
                B[j_idx] = rhs

            # --- Учёт граничных значений в правой части ---
            # Члены -r u_0 и -r u_N с нового (k-го) слоя переносятся в B,
            # так как u_0 и u_N известны из граничных условий.
            B[0] += r * A[k, 0]           # левая граница
            B[-1] += r * A[k, N-1]        # правая граница

            # Решение системы для внутренних узлов
            u_new_inner = np.linalg.solve(C, B)
            A[k, 1:N-1] = u_new_inner

            if verbose and k % 10 == 0:
                print(f"  Выполнен слой k={k}/{M-1}")

        return A, h, delta

    def _get_delayed_value(self, t_current, delta, A, layer_index, j):
        """
        Кусочно-линейная интерполяция значения u(x_j, t_current - τ)
        по дискретной предыстории.
        """
        t_delayed = t_current - self.model.tau
        if t_delayed <= 0.0:
            x_j = j * self.L / (A.shape[1] - 1)
            return self.model.initial_condition(x_j, t_delayed)
        else:
            m = int(np.floor(t_delayed / delta))
            if m >= A.shape[0] - 1:
                m = A.shape[0] - 2
            t_m = m * delta
            t_next = (m + 1) * delta
            w_next = (t_delayed - t_m) / delta
            w_curr = 1.0 - w_next
            return w_curr * A[m, j] + w_next * A[m+1, j]

    def compute_error(self, A, h, delta, M, N):
        """
        Вычисляет максимальную по модулю и среднеквадратичную ошибку
        относительно точного решения модели.
        """
        # Сетки для точного решения
        x = np.linspace(0, self.L, N)
        t = np.linspace(0, self.T, M)
        X, T_grid = np.meshgrid(x, t)
        exact = self.model.exact_solution(X, T_grid)

        diff = np.abs(A - exact)
        max_err = np.max(diff)
        l2_err = np.sqrt(np.mean(diff**2))
        return max_err, l2_err

    def plot_solution(self, A, h, delta, M, N, title="Решение", stride_t=1):
        """
        Отображает трёхмерный график численного решения (красные точки)
        и каркас точного решения (зелёная сетка).
        """
        XX, TT, ZZ = [], [], []
        for k in range(0, M, stride_t):
            t = k * delta
            for j in range(N):
                x = j * h
                XX.append(x)
                TT.append(t)
                ZZ.append(A[k, j])

        XX, TT, ZZ = np.array(XX), np.array(TT), np.array(ZZ)

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(projection='3d')
        ax.scatter(XX, TT, ZZ, color='red', s=12, alpha=1.0, edgecolors='none',
                   label='Численное решение')
        ax.set_xlabel('x'); ax.set_ylabel('t'); ax.set_zlabel('φ')
        ax.set_title(title)

        # Точное решение на более частой сетке для каркаса
        xx = np.linspace(0, self.L, 100)
        tt = np.linspace(0, self.T, 100)
        X_grid, T_grid = np.meshgrid(xx, tt)
        Z_exact = self.model.exact_solution(X_grid, T_grid)
        ax.plot_wireframe(X_grid, T_grid, Z_exact, color='green', alpha=0.6,
                          linewidth=0.5, label='Точное решение')
        ax.legend()
        plt.show()

    @staticmethod
    def save_all_results(results_list, model_cls, filename='results.csv'):
        model_keys = model_cls.param_info()
        model_names = [p[0] for p in model_keys]
        scheme_names = ['s', 'L', 'T', 'N', 'M']
        calc_names = ['h', 'delta', 'max_err', 'l2_err', 'M/N', 'h/delta']
        header = ['model'] + model_names + scheme_names + calc_names

        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for rec in results_list:
                row = [model_cls.__name__]
                for name in header[1:]:
                    if name in rec:
                        val = rec[name]
                        if name == 'M/N':
                            val = round(rec['M'] / rec['N'], 6) if rec.get('N') else ''
                        elif name == 'h/delta':
                            val = round(rec['h'] / rec['delta'], 6) if rec.get('delta') else ''
                        elif name == 'max_err' or name == 'l2_err':
                            val = round(val, 6)
                        row.append(val)
                    else:
                        row.append('')
                writer.writerow(row)
        print(f"Сохранено {len(results_list)} записей в {filename}")


# ----------------------------------------------------------------------
# Временный пример использования (будет заменён графическим интерфейсом)
# ----------------------------------------------------------------------
if __name__ == '__main__':
    from pde_models import SineGordonKinkModel

    # Параметры модели
    model = SineGordonKinkModel(
        a=1.0,          # скорость распространения
        tau=0.0,        # запаздывание (0 – тест без запаздывания)
        m=1.0,          # форма кинка
        u_kin=0.5,      # скорость кинка
        delta_kin=0.0   # сдвиг
    )

    # Параметры схемы
    s = 0.3             # весовой коэффициент
    L = 1.0
    T = 1.0

    solver = DelayPDESolver(model, s=s, L=L, T=T)

    # Сетка, удовлетворяющая условию устойчивости для s=0.3 (Δ/h > 2.45)
    N = 20
    h = L / (N - 1)
    M = int(T / (2.5 * h)) + 1   # Δ/h ≈ 2.5

    print(f"Расчёт при N={N}, M={M} (Δ/h={T/(M-1)/h:.3f})")
    A, h, delta = solver.solve(N, M, verbose=True)
    max_err, l2_err = solver.compute_error(A, h, delta, M, N)
    print(f"Максимальная ошибка: {max_err:.6e}")
    print(f"L2 ошибка: {l2_err:.6e}")

    # Визуализация
    solver.plot_solution(A, h, delta, M, N, title="Кинк Sine‑Gordon (s=0.3)")