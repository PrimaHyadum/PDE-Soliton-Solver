"""
Модуль с моделями дифференциальных уравнений в частных производных,
допускающих солитоноподобные решения.
Все модели должны наследоваться от абстрактного класса PDEModel.
"""

from abc import ABC, abstractmethod
import numpy as np


class PDEModel(ABC):
    """
    Абстрактный класс уравнения гиперболического типа с запаздыванием:

        u_tt = a^2 u_xx + f(u, u_t(·))

    Параметры:
        a   – скорость распространения возмущений (коэффициент при u_xx)
        tau – постоянное запаздывание в функционале f
    """
    def __init__(self, a=1.0, tau=0.0):
        self.a = a
        self.tau = tau

    @classmethod
    def param_info(cls):
        """Возвращает список (имя, значение_по_умолчанию, подсказка) для GUI и CSV."""
        return []  # переопределить в наследниках

    @abstractmethod
    def exact_solution(self, x, t):
        """
        Точное (аналитическое) решение u(x,t).
        Используется для задания начальных/граничных условий и оценки погрешности.
        """
        pass

    @abstractmethod
    def initial_condition(self, x, t):
        """
        Начальное условие: u(x,t) при t ∈ [-τ, 0].
        Обычно совпадает с exact_solution(x, t).
        """
        pass

    @abstractmethod
    def initial_derivative(self, x):
        """
        Производная du/dt(x, 0) для построения второго временного слоя.
        """
        pass

    @abstractmethod
    def source_term(self, u):
        """
        Нелинейный источник f(u) (правая часть уравнения без запаздывания).
        """
        pass

    def delayed_source_term(self, u_delayed):
        """
        Источник с учётом запаздывания: f(u(x, t-τ)).
        По умолчанию совпадает с source_term (можно переопределить в наследниках).
        """
        return self.source_term(u_delayed)

    @classmethod
    def description(cls):
        """Возвращает строку с уравнением и аналитическим решением."""
        return "Уравнение не задано."


class SineGordonKinkModel(PDEModel):
    """
    Уравнение синус-Гордона: u_tt - a² u_xx + sin(u) = 0.

    Аналитическое решение – кинк:

        u(x,t) = 4·arctan( exp( m·γ·(x - v·t) + δ ) ),   γ = 1/√(1 - v²)

    Параметры кинка:
        m         – параметр формы (обычно 1)
        u_kin (v) – скорость кинка (|v| < 1)
        delta_kin (δ) – начальный сдвиг
    """
    def __init__(self, a=1.0, tau=0.0, m=1.0, u_kin=0.5, delta_kin=0.0):
        super().__init__(a, tau)
        self.m = m
        self.u_kin = u_kin          # скорость кинка
        self.delta_kin = delta_kin  # сдвиг

    @classmethod
    def param_info(cls):
        return [
            ('a', 1.0, 'Скорость распространения возмущений'),
            ('tau', 0.0, 'Постоянное запаздывание (τ)'),
            ('m', 1.0, 'Параметр формы кинка'),
            ('u_kin', 0.5, 'Скорость кинка (|v| < 1)'),
            ('delta_kin', 0.0, 'Сдвиг кинка (δ)')
        ]

    def exact_solution(self, x, t):
        gamma = 1.0 / np.sqrt(1.0 - self.u_kin**2)
        arg = self.m * gamma * (x - self.u_kin * t) + self.delta_kin
        return 4.0 * np.arctan(np.exp(arg))

    def initial_condition(self, x, t):
        return self.exact_solution(x, t)

    def initial_derivative(self, x):
        gamma = 1.0 / np.sqrt(1.0 - self.u_kin**2)
        arg = self.m * gamma * x + self.delta_kin
        exp_arg = np.exp(arg)
        return -4.0 * self.m * gamma * self.u_kin * exp_arg / (1.0 + exp_arg**2)

    def source_term(self, u):
        """f(u) = -sin(u)"""
        return -np.sin(u)

    @classmethod
    def description(cls):
        return ("Уравнение:  φ_tt - a² φ_xx + sin(φ) = 0\n"
                "Аналитический кинк: φ(x,t) = 4·arctan(exp(m·γ·(x - v·t) + δ)), γ = 1/√(1 - v²)")


class Phi4KinkModel(PDEModel):
    """
    Уравнение φ⁴: u_tt - a² u_xx + m^2*(u^3 - u) = 0
    Аналитическое решение – кинк: u(x,t) = tanh(m/√2 * γ * (x - v*t) + δ)
    """
    def __init__(self, a=1.0, tau=0.0, m=1.0, u_kin=0.5, delta_kin=0.0):
        super().__init__(a, tau)
        self.m = m
        self.u_kin = u_kin
        self.delta_kin = delta_kin

    @classmethod
    def param_info(cls):
        return [
            ('a', 1.0, 'Скорость распространения возмущений'),
            ('tau', 0.0, 'Постоянное запаздывание (τ)'),
            ('m', 1.0, 'Параметр формы кинка'),
            ('u_kin', 0.5, 'Скорость кинка (|v| < 1)'),
            ('delta_kin', 0.0, 'Сдвиг кинка (δ)')
        ]

    def exact_solution(self, x, t):
        gamma = 1.0 / np.sqrt(1.0 - self.u_kin**2)
        arg = self.m / np.sqrt(2) * gamma * (x - self.u_kin * t) + self.delta_kin
        return np.tanh(arg)

    def initial_condition(self, x, t):
        return self.exact_solution(x, t)

    def initial_derivative(self, x):
        gamma = 1.0 / np.sqrt(1.0 - self.u_kin**2)
        arg = self.m / np.sqrt(2) * gamma * x + self.delta_kin
        return -(self.m * gamma * self.u_kin / np.sqrt(2)) * (1.0 / np.cosh(arg))**2

    def source_term(self, u):
        return self.m**2 * (u - u**3)

    @classmethod
    def description(cls):
        return ("Уравнение:  u_tt - a² u_xx + m²(u³ - u) = 0\n"
                "Аналитический кинк: u(x,t) = tanh(m/√2·γ·(x - v·t) + δ)")


class DoubleSineGordonKinkModel(PDEModel):
    """
    Двойное уравнение синус-Гордона: u_tt - a² u_xx + sin(u) + λ sin(2u) = 0.
    """
    def __init__(self, a=1.0, tau=0.0, m=1.0, u_kin=0.5, delta_kin=0.0, lam=0.5):
        super().__init__(a, tau)
        self.m = m
        self.u_kin = u_kin
        self.delta_kin = delta_kin
        self.lam = lam

    def exact_solution(self, x, t):
        gamma = 1.0 / np.sqrt(1.0 - self.u_kin**2)
        k = np.sqrt(1 + 2*self.lam)
        arg = self.m * gamma * (x - self.u_kin * t) * k / 2 + self.delta_kin
        return 2 * np.arctan(np.sqrt(1/(1+2*self.lam)) * np.tanh(arg))

    def initial_condition(self, x, t):
        return self.exact_solution(x, t)

    def initial_derivative(self, x):
        gamma = 1.0 / np.sqrt(1.0 - self.u_kin**2)
        k = np.sqrt(1 + 2*self.lam)
        arg = k/2 * self.m * gamma * x + self.delta_kin
        sech = 1.0 / np.cosh(arg)
        return -(self.m * gamma * self.u_kin * k / 2) * (np.sqrt(1/(1+2*self.lam)) * sech**2)

    def source_term(self, u):
        return -np.sin(u) - self.lam * np.sin(2*u)

    @classmethod
    def param_info(cls):
        return [
            ('a', 1.0, 'Скорость распространения возмущений'),
            ('tau', 0.0, 'Постоянное запаздывание (τ)'),
            ('m', 1.0, 'Параметр формы кинка'),
            ('u_kin', 0.5, 'Скорость кинка (|v| < 1)'),
            ('delta_kin', 0.0, 'Сдвиг кинка (δ)'),
            ('lam', 0.5, 'Коэффициент λ при sin(2u)')
        ]

    @classmethod
    def description(cls):
        return ("Уравнение:  u_tt - a² u_xx + sin(u) + λ sin(2u) = 0\n"
                "Аналитический кинк: u(x,t) = 2·arctan(√(1/(1+2λ))·tanh(√(1+2λ)/2·m·γ·(x - v·t) + δ))")