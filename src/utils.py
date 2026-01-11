"""
Вспомогательные функции для экспериментов с портфелем.

"""

import numpy as np
import pandas as pd
import yfinance as yf


def load_stock_data(tickers, start_date, end_date, interval='1d'):
    """
    Качаю данные по акциям через yfinance и считаю дневные доходности в процентах.
    """
    print(f"Загрузка данных: {len(tickers)} активов")
    print(f"Период: {start_date} - {end_date}")

    data = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        interval=interval,
        progress=False
    )

    # интересуют только цены закрытия
    if len(tickers) == 1:
        prices = data['Close'].to_frame()
        prices.columns = [tickers[0]]
    else:
        prices = data['Close']

    # выбрасываем строки с пропущенными значениями
    prices = prices.dropna()

    # считаем относительное изменение цены и умножаем на 100, чтобы были проценты
    returns = prices.pct_change().dropna() * 100

    print(f"Загружено: {len(returns)} торговых дней\n")

    return prices, returns


def run_portfolio_backtest(agent, returns_df, transaction_cost=0.001, rebalance_freq=1):
    """
    Прогоняю выбранного агента по ряду доходностей и считаю,
    какую доходность дал бы его портфель.

    Параметры:
    - agent: объект агента (должен иметь get_weights и update)
    - returns_df: DataFrame или numpy-массив с дневными доходностями активов
    - transaction_cost: ставка комиссий (например, 0.001 = 0.1%)
    - rebalance_freq: раз в сколько дней ребалансируем портфель
    """
    # приводим к numpy-массиву на всякий случай
    if hasattr(returns_df, 'values'):
        returns_array = returns_df.values
    else:
        returns_array = returns_df

    portfolio_returns = []
    weights_history = []
    costs_history = []

    prev_weights = None

    for t in range(len(returns_array)):
        # запрашиваем веса у агента
        if hasattr(agent, 'get_weights'):
            # для UCB передаём номер шага, там это используется
            if 'UCB' in agent.get_name():
                weights = agent.get_weights(t)
            else:
                weights = agent.get_weights()
        else:
            # запасной вариант — равновзвешенный портфель
            n_assets = returns_array.shape[1]
            weights = np.ones(n_assets) / n_assets

        weights_history.append(weights.copy())

        # доходности всех активов за день t
        returns_vector = returns_array[t, :]

        # дневная доходность портфеля = сумма w_i * r_i
        portfolio_return = np.sum(weights * returns_vector)

        # считаем комиссию за ребалансировку (если сегодня день ребаланса)
        cost_today = 0.0
        if t % rebalance_freq == 0 and prev_weights is not None:
            # насколько поменялись веса по модулю
            weight_changes = np.abs(weights - prev_weights)
            # суммарная "перетасовка" капитала * ставка комиссии
            cost_today = np.sum(weight_changes) * transaction_cost

        prev_weights = weights.copy()

        # чистая доходность с учётом комиссий
        net_return = portfolio_return - cost_today

        portfolio_returns.append(net_return)
        costs_history.append(cost_today)

        # обновляем внутреннее состояние агента
        agent.update(returns_vector)

    result = {
        'returns': portfolio_returns,
        'weights': weights_history,
        'costs': costs_history,
    }

    return result


def run_agent_with_Q_history(agent, returns_df):
    """
    Прогоняю агента по данным и сохраняю,
    как меняются его оценки (Q или mu) со временем.
    Нужно только для графиков.
    """
    if hasattr(returns_df, 'values'):
        returns_array = returns_df.values
    else:
        returns_array = returns_df

    Q_history = []

    for t in range(len(returns_array)):
        returns_vector = returns_array[t, :]
        agent.update(returns_vector)

        if hasattr(agent, 'Q'):
            Q_history.append(agent.Q.copy())
        elif hasattr(agent, 'mu'):
            Q_history.append(agent.mu.copy())

    return np.array(Q_history)


def calculate_sharpe_ratio(returns):
    """
    Sharpe Ratio:
    средняя дневная доходность / дневная волатильность * sqrt(252).
    Без учёта безрисковой ставки.
    """
    returns = np.array(returns)
    if len(returns) == 0:
        return 0.0

    mean_return = np.mean(returns)
    std_return = np.std(returns)

    if std_return == 0:
        return 0.0

    sharpe = (mean_return / std_return) * np.sqrt(252)
    return sharpe


def calculate_max_drawdown(cumulative_returns):
    """
    Максимальная просадка портфеля от предыдущего максимума.
    cumulative_returns — кумулятивная доходность по дням.
    """
    cumulative_returns = np.array(cumulative_returns)
    if len(cumulative_returns) == 0:
        return 0.0

    running_max = np.maximum.accumulate(cumulative_returns)
    drawdown = (cumulative_returns - running_max) / (running_max + 1e-10)
    max_dd = np.min(drawdown) * 100
    return max_dd


def calculate_sortino_ratio(returns):
    """
    Sortino Ratio — похож на Sharpe, но в знаменателе только
    стандартное отклонение отрицательных доходностей (штрафует только за падения).
    """
    returns = np.array(returns)
    if len(returns) == 0:
        return 0.0

    mean_return = np.mean(returns)
    downside_returns = returns[returns < 0]

    if len(downside_returns) == 0:
        return np.inf

    downside_std = np.std(downside_returns)
    if downside_std == 0:
        return 0.0

    sortino = (mean_return / downside_std) * np.sqrt(252)
    return sortino


def calculate_metrics(returns):
    """
    Считаю набор базовых метрик по стратегии и возвращаю словарь.
    """
    returns = np.array(returns)
    cumulative = np.cumsum(returns)

    if len(returns) == 0:
        return {
            'Общая доходность': 0.0,
            'Средняя доходность': 0.0,
            'Волатильность': 0.0,
            'Sharpe Ratio': 0.0,
            'Sortino Ratio': 0.0,
            'Max Drawdown': 0.0,
            'Win Rate': 0.0,
        }

    metrics = {
        'Общая доходность': cumulative[-1],
        'Средняя доходность': np.mean(returns),
        'Волатильность': np.std(returns),
        'Sharpe Ratio': calculate_sharpe_ratio(returns),
        'Sortino Ratio': calculate_sortino_ratio(returns),
        'Max Drawdown': calculate_max_drawdown(cumulative),
        'Win Rate': np.sum(returns > 0) / len(returns) * 100,
    }

    return metrics


def train_test_split(data, train_ratio=0.8):
    """
    Разделение временного ряда на train и test.
    Берём первые train_ratio наблюдений в train, остальные в test.
    """
    split_idx = int(len(data) * train_ratio)
    train_data = data.iloc[:split_idx]
    test_data = data.iloc[split_idx:]
    return train_data, test_data
