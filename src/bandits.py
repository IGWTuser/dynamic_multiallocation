"""
Агенты для портфельной аллокации.

"""

import numpy as np


class SoftmaxPortfolioAgent:
    """
    Агент: хранит оценки доходности Q для активов
    и превращает их в веса портфеля через Softmax.
    """
    def __init__(self, k, tau=1.0):
        # k — сколько у нас активов
        self.k = k
        # tau — "температура" для Softmax (чем меньше, тем более жадный выбор)
        self.tau = tau
        # Q[i] — оценка средней доходности i-го актива
        self.Q = np.zeros(k)
        # N[i] — сколько раз видели доходность i-го актива
        self.N = np.zeros(k)
        # изначально портфель равновзвешенный
        self.weights = np.ones(k) / k

    def get_weights(self):
        # переводим Q в веса портфеля через Softmax
        exp_values = np.exp(self.Q / self.tau)
        self.weights = exp_values / np.sum(exp_values)
        return self.weights

    def update(self, returns_vector):
        # обычное обновление Q как среднего по всем наблюдениям
        for i in range(self.k):
            self.N[i] += 1
            self.Q[i] += (returns_vector[i] - self.Q[i]) / self.N[i]

    def get_name(self):
        return f'Softmax (tau={self.tau})'


class UCBRiskPortfolioAgent:
    """
    Агент: модифицированный UCB с учётом риска.
    UCB_i = Q_i + c * sqrt(ln(t) / N_i) - lambda * volatility_i.
    Потом прогоняем UCB через Softmax и получаем веса.
    """
    def __init__(self, k, c=2.0, risk_penalty=0.1):
        self.k = k
        self.c = c
        # risk_penalty = лямбда из формулы, штраф за волатильность
        self.risk_penalty = risk_penalty
        self.Q = np.zeros(k)
        self.N = np.zeros(k)
        # стартовая оценка волатильности — 1 для всех
        self.volatility = np.ones(k)
        self.weights = np.ones(k) / k
        # сюда складываю истории доходностей по каждому активу
        self.returns_history = [[] for _ in range(k)]

    def get_weights(self, t):
        """
        Считаю UCB для каждого актива и перевожу их в веса через Softmax.

        """
        ucb_values = np.zeros(self.k)

        for i in range(self.k):
            if self.N[i] == 0:
                exploration = 1e3
            else:
                exploration = self.c * np.sqrt(np.log(t + 1) / (self.N[i] + 1e-10))

            risk = self.risk_penalty * self.volatility[i]
            ucb_values[i] = self.Q[i] + exploration - risk

        # Нормализация
        ucb_values = ucb_values - np.max(ucb_values)
        
        exp_values = np.exp(ucb_values)
        self.weights = exp_values / np.sum(exp_values)
        return self.weights
        
    def update(self, returns_vector):
        # обновляю Q, N и оценку волатильности
        for i in range(self.k):
            self.N[i] += 1
            self.Q[i] += (returns_vector[i] - self.Q[i]) / self.N[i]

            # обновляю историю доходностей для этого актива
            self.returns_history[i].append(returns_vector[i])
            # ограничиваем окно 30 днями
            if len(self.returns_history[i]) > 30:
                self.returns_history[i].pop(0)

            # считаю std по окну как меру риска
            if len(self.returns_history[i]) > 1:
                self.volatility[i] = np.std(self.returns_history[i])

    def get_name(self):
        return f'UCB-Risk (c={self.c}, lam={self.risk_penalty})'


class ConstantAlphaPortfolioAgent:
    """
    Агент: обновляет Q по формуле Constant Alpha (экспоненциальное сглаживание).
    """
    def __init__(self, k, alpha=0.1, tau=1.0):
        self.k = k
        # alpha — насколько сильно учитываем новое наблюдение
        self.alpha = alpha
        self.tau = tau
        self.Q = np.zeros(k)
        self.weights = np.ones(k) / k

    def get_weights(self):
        exp_values = np.exp(self.Q / self.tau)
        self.weights = exp_values / np.sum(exp_values)
        return self.weights

    def update(self, returns_vector):
        # Q <- Q + alpha * (r - Q)
        for i in range(self.k):
            self.Q[i] += self.alpha * (returns_vector[i] - self.Q[i])

    def get_name(self):
        return f'Constant-Alpha (a={self.alpha})'


class ThompsonSamplingPortfolioAgent:
    """
    Агент: Thompson Sampling для доходностей.
    Для простоты считаем, что доходности ~ Normal(mu, 1/precision).
    """
    def __init__(self, k, tau=1.0):
        self.k = k
        self.tau = tau
        # mu[i] — оценка среднего по активу i
        self.mu = np.zeros(k)
        # precision[i] — насколько уверены в mu (по сути, число наблюдений)
        self.precision = np.ones(k)
        # n[i] — реально количество наблюдений (использую для обновления mu)
        self.n = np.zeros(k)
        self.weights = np.ones(k) / k

    def get_weights(self):
        # сэмплирую "кандидатную" доходность из Normal(mu, sigma),
        # где sigma уменьшается с ростом precision
        samples = np.random.normal(self.mu, 1.0 / np.sqrt(self.precision + 1e-5))
        # дальше — Softmax по этим сэмплам
        exp_values = np.exp(samples / self.tau)
        self.weights = exp_values / np.sum(exp_values)
        return self.weights

    def update(self, returns_vector):
        # обновляю mu и precision как sample average
        for i in range(self.k):
            self.n[i] += 1
            self.mu[i] = (self.mu[i] * (self.n[i] - 1) + returns_vector[i]) / self.n[i]
            self.precision[i] = self.n[i]

    def get_name(self):
        return 'Thompson Sampling'


class EqualWeightAgent:
    """
    Самый простой baseline: держим одинаковую долю во всех активах,
    без какого‑либо обучения.
    """
    def __init__(self, k):
        self.k = k
        self.weights = np.ones(k) / k

    def get_weights(self):
        return self.weights

    def update(self, returns_vector):
        # агент ничего не учит, просто игнорируем update
        pass

    def get_name(self):
        return 'Equal Weight'

# взял из интернета, перепроверил
class MinimumVarianceAgent:
    """
    Агент в стиле Markowitz: пытается подобрать веса с минимальной дисперсией
    по последнему окну из window дней. 
    """
    def __init__(self, k, window=30):
        self.k = k
        # окно для оценки ковариации
        self.window = window
        self.weights = np.ones(k) / k
        # здесь хранятся вектора дневных доходностей для расчёта ковариации
        self.returns_history = []

    def get_weights(self):
        # если данных меньше, чем окно, используем равные веса
        if len(self.returns_history) < self.window:
            return np.ones(self.k) / self.k

        # собирает матрицу [window, k]
        returns_matrix = np.array(self.returns_history[-self.window:])
        # ковариационная матрица [k, k]
        cov_matrix = np.cov(returns_matrix.T)

        try:
            #  небольшой шум на диагональ, чтобы матрица точно была обратимой
            inv_cov = np.linalg.inv(cov_matrix + np.eye(self.k) * 1e-5)
            ones = np.ones(self.k)
            # формула минимум-дисперсионного портфеля
            weights = inv_cov @ ones / (ones @ inv_cov @ ones)
            # обрезает отрицательные веса 
            weights = np.clip(weights, 0, 1)
            # нормирую, чтобы сумма весов была ровно 1
            weights = weights / np.sum(weights)
            self.weights = weights
        except Exception:
            # если что-то пошло не так
            self.weights = np.ones(self.k) / self.k

        return self.weights

    def update(self, returns_vector):
        # добавляю новый день в историю
        self.returns_history.append(returns_vector)
        # чтобы список не разрастался бесконечно, ограничиваем размер
        if len(self.returns_history) > self.window * 2:
            self.returns_history.pop(0)

    def get_name(self):
        return f'Min-Variance (w={self.window})'
