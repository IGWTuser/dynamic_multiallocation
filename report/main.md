# Динамическая мультиаллокация портфеля

## Попробую с помощью методов ML реализовать аллокацию портфеля по 10 активам американского рынка акций. 

В данном notebook'е будет представлены графики куммулятивной доходности для агентов и их сравнение с равновзвешенным портфелем.

Реализован учёт транзакционных издержек, а также проверка того как частота аллкации влияет на доходность агента.

## 1. Импорт библиотек


```python

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

%load_ext autoreload
%autoreload 2

from src.bandits import (
    SoftmaxPortfolioAgent,
    UCBRiskPortfolioAgent,
    ConstantAlphaPortfolioAgent,
    ThompsonSamplingPortfolioAgent,
    EqualWeightAgent,
    MinimumVarianceAgent
)

from src.utils import (
    load_stock_data,
    run_portfolio_backtest,
    calculate_metrics,
    run_agent_with_Q_history,
    train_test_split
)

plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11
%matplotlib inline
```

## 2. Выбор активов и загрузка данных


```python
tickers = [
    'AAPL',  # Apple
    'MSFT',  # Microsoft 
    'JPM',   # JPMorgan Chase 
    'V',     # Visa 
    'JNJ',   # Johnson & Johnson
    'UNH',   # UnitedHealth 
    'XOM',   # Exxon Mobil 
    'PG',    # Procter & Gamble
    'WMT',   # Walmart 
    'VNQ'    # Vanguard Real Estate 
]

start_date = '2016-01-01'
end_date = '2017-12-31'

prices, returns = load_stock_data(
    tickers,
    start_date=start_date,  # убрал .strftime()
    end_date=end_date        # убрал .strftime()
)
print('Первые строки доходностей:')
display(returns.head())
```

    Загрузка данных: 10 активов
    Период: 2016-01-01 - 2017-12-31
    Загружено: 502 торговых дней
    
    Первые строки доходностей:



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Ticker</th>
      <th>AAPL</th>
      <th>JNJ</th>
      <th>JPM</th>
      <th>MSFT</th>
      <th>PG</th>
      <th>UNH</th>
      <th>V</th>
      <th>VNQ</th>
      <th>WMT</th>
      <th>XOM</th>
    </tr>
    <tr>
      <th>Date</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2016-01-05</th>
      <td>-2.505900</td>
      <td>0.417979</td>
      <td>0.172893</td>
      <td>0.456188</td>
      <td>0.319006</td>
      <td>0.188901</td>
      <td>0.752999</td>
      <td>1.929675</td>
      <td>2.375525</td>
      <td>0.852064</td>
    </tr>
    <tr>
      <th>2016-01-06</th>
      <td>-1.957004</td>
      <td>-0.505458</td>
      <td>-1.443587</td>
      <td>-1.816507</td>
      <td>-0.966669</td>
      <td>-1.019871</td>
      <td>-1.311167</td>
      <td>-0.274026</td>
      <td>1.001284</td>
      <td>-0.832054</td>
    </tr>
    <tr>
      <th>2016-01-07</th>
      <td>-4.220447</td>
      <td>-1.165420</td>
      <td>-4.043975</td>
      <td>-3.478295</td>
      <td>-0.873390</td>
      <td>-2.943967</td>
      <td>-1.966266</td>
      <td>-1.948283</td>
      <td>2.328848</td>
      <td>-1.600620</td>
    </tr>
    <tr>
      <th>2016-01-08</th>
      <td>0.528803</td>
      <td>-1.068361</td>
      <td>-2.239876</td>
      <td>0.306700</td>
      <td>-1.567731</td>
      <td>-1.721838</td>
      <td>-1.233214</td>
      <td>-1.337394</td>
      <td>-2.291250</td>
      <td>-2.020188</td>
    </tr>
    <tr>
      <th>2016-01-11</th>
      <td>1.619227</td>
      <td>-0.601033</td>
      <td>-0.152783</td>
      <td>-0.057286</td>
      <td>0.921389</td>
      <td>-0.526525</td>
      <td>1.427028</td>
      <td>0.568047</td>
      <td>1.070227</td>
      <td>-1.338868</td>
    </tr>
  </tbody>
</table>
</div>


## 3. Проведём первичный анализ цен и доходностей


```python
fig, axes = plt.subplots(2, 1, figsize=(14, 10))

normalized_prices = (prices / prices.iloc[0]) * 100
for ticker in tickers:
    axes[0].plot(normalized_prices.index, normalized_prices[ticker], label=ticker, linewidth=1.5)
axes[0].set_xlabel('Дата')
axes[0].set_ylabel('Нормализованная цена (база = 100)')
axes[0].set_title('Динамика цен активов')
axes[0].legend(loc='best', ncol=5)
axes[0].grid(True, alpha=0.3)

cumulative_prices = (prices / prices.iloc[0] - 1) * 100
for ticker in tickers:
    axes[1].plot(cumulative_prices.index, cumulative_prices[ticker], label=ticker, linewidth=1.5)
axes[1].set_xlabel('Дата')
axes[1].set_ylabel('Кумулятивная доходность (%)')
axes[1].set_title('Кумулятивные доходности активов')
axes[1].legend(loc='best', ncol=5)
axes[1].grid(True, alpha=0.3)
axes[1].axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)

plt.tight_layout()
plt.show()
```


    
![png](main_files/main_7_0.png)
    



```python
plt.figure(figsize=(10, 8))
corr = returns.corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True)
plt.title('Корреляция дневных доходностей')
plt.tight_layout()
plt.show()
```


    
![png](main_files/main_8_0.png)
    


## 4. Train / Test split


```python
train_returns, test_returns = train_test_split(returns, train_ratio=0.8)

print(f'Train: {len(train_returns)} дней, {train_returns.index[0].date()} - {train_returns.index[-1].date()}')
print(f'Test:  {len(test_returns)} дней, {test_returns.index[0].date()} - {test_returns.index[-1].date()}')
```

    Train: 401 дней, 2016-01-05 - 2017-08-07
    Test:  101 дней, 2017-08-08 - 2017-12-29


## 5. Настройка агентов


```python
k = len(tickers)

agents = [
    EqualWeightAgent(k),
    MinimumVarianceAgent(k, window=30),
    SoftmaxPortfolioAgent(k, tau=0.5),
    SoftmaxPortfolioAgent(k, tau=1.0),
    ConstantAlphaPortfolioAgent(k, alpha=0.1, tau=1.0),
    UCBRiskPortfolioAgent(k, c=2.0, risk_penalty=0.1),
    UCBRiskPortfolioAgent(k, c=2.0, risk_penalty=0.5),
    ThompsonSamplingPortfolioAgent(k, tau=1.0)
]

print('Агенты:')
for a in agents:
    print( a.get_name())
```

    Агенты:
    Equal Weight
    Min-Variance (w=30)
    Softmax (tau=0.5)
    Softmax (tau=1.0)
    Constant-Alpha (a=0.1)
    UCB-Risk (c=2.0, lam=0.1)
    UCB-Risk (c=2.0, lam=0.5)
    Thompson Sampling


## 6. Backtesting портфельных стратегий


```python
portfolio_results = {}



for agent_proto in agents:
    # создаю новый экземпляр агента того же типа с теми же параметрами
    if isinstance(agent_proto, SoftmaxPortfolioAgent):
        agent = SoftmaxPortfolioAgent(k=len(tickers), tau=agent_proto.tau)
    elif isinstance(agent_proto, ConstantAlphaPortfolioAgent):
        agent = ConstantAlphaPortfolioAgent(k=len(tickers),
                                            alpha=agent_proto.alpha,
                                            tau=agent_proto.tau)
    elif isinstance(agent_proto, UCBRiskPortfolioAgent):
        agent = UCBRiskPortfolioAgent(k=len(tickers),
                                      c=agent_proto.c,
                                      risk_penalty=agent_proto.risk_penalty)
    elif isinstance(agent_proto, ThompsonSamplingPortfolioAgent):
        agent = ThompsonSamplingPortfolioAgent(k=len(tickers), tau=agent_proto.tau)
    elif isinstance(agent_proto, EqualWeightAgent):
        agent = EqualWeightAgent(k=len(tickers))
    elif isinstance(agent_proto, MinimumVarianceAgent):
        agent = MinimumVarianceAgent(k=len(tickers), window=agent_proto.window)
    else:
        agent = EqualWeightAgent(k=len(tickers))

    name = agent.get_name()
    print(f'Агент: {name}')

    # 1) Обучение на train (без комиссий)
    print(f'    Обучение на train ({len(train_returns)} дней)')
    _ = run_portfolio_backtest(
        agent,
        train_returns,
        transaction_cost=0.0,
        rebalance_freq=1
    )

    # 2) Проверка на test с комиссиями
    print(f'    Backtest на test ({len(test_returns)} дней)')
    res = run_portfolio_backtest(
        agent,
        test_returns,
        transaction_cost=0.003,
        rebalance_freq=1
    )

    portfolio_results[name] = res
    print()  # пустая строка для разделения

```

    Агент: Equal Weight
        Обучение на train (401 дней)
        Backtest на test (101 дней)
    
    Агент: Min-Variance (w=30)
        Обучение на train (401 дней)
        Backtest на test (101 дней)
    
    Агент: Softmax (tau=0.5)
        Обучение на train (401 дней)
        Backtest на test (101 дней)
    
    Агент: Softmax (tau=1.0)
        Обучение на train (401 дней)
        Backtest на test (101 дней)
    
    Агент: Constant-Alpha (a=0.1)
        Обучение на train (401 дней)
        Backtest на test (101 дней)
    
    Агент: UCB-Risk (c=2.0, lam=0.1)
        Обучение на train (401 дней)
        Backtest на test (101 дней)
    
    Агент: UCB-Risk (c=2.0, lam=0.5)
        Обучение на train (401 дней)
        Backtest на test (101 дней)
    
    Агент: Thompson Sampling
        Обучение на train (401 дней)
        Backtest на test (101 дней)
    


## 7. Кумулятивная доходность портфелей


```python
plt.figure(figsize=(14, 7))
dates = test_returns.index

for name, res in portfolio_results.items():
    cumulative = np.cumsum(res['returns'])
    plt.plot(dates, cumulative, label=name, linewidth=2)

plt.xlabel('Дата')
plt.ylabel('Кумулятивная доходность (%)')
plt.title('Кумулятивная доходность портфельных стратегий')
plt.legend(loc='best', fontsize=9, ncol=2)
plt.grid(True, alpha=0.5)
plt.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
plt.tight_layout()
plt.show()
```


    
![png](main_files/main_16_0.png)
    


## 8. Динамика весов портфеля


```python
# Динамика весов для всех агентов
for agent_name in portfolio_results.keys():
    if agent_name == 'Equal Weight':
        # для равновзвешенного можно пропустить
        continue

    weights_array = np.array(portfolio_results[agent_name]['weights'])
    dates = test_returns.index

    plt.figure(figsize=(14, 7))
    for i, ticker in enumerate(tickers):
        plt.plot(dates, weights_array[:, i], label=ticker, linewidth=1.5)

    plt.xlabel('Дата')
    plt.ylabel('Вес в портфеле')
    plt.title(f'Динамика весов: {agent_name}')
    plt.legend(loc='best', ncol=5)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.show()

```


    
![png](main_files/main_18_0.png)
    



    
![png](main_files/main_18_1.png)
    



    
![png](main_files/main_18_2.png)
    



    
![png](main_files/main_18_3.png)
    



    
![png](main_files/main_18_4.png)
    



    
![png](main_files/main_18_5.png)
    



    
![png](main_files/main_18_6.png)
    



```python
# Средние веса по агентам 
agent_names = []
mean_weights_all = []

for agent_name, res in portfolio_results.items():
    weights_array = np.array(res['weights'])  
    mean_weights = weights_array.mean(axis=0) # средний вес каждого актива
    agent_names.append(agent_name)
    mean_weights_all.append(mean_weights)

mean_weights_all = np.array(mean_weights_all)  # shape: [num_agents, k]

# Столбчатая диаграмма
x = np.arange(len(agent_names))
width = 0.08  # ширина одного столбика

plt.figure(figsize=(16, 7))

for i, ticker in enumerate(tickers):
    plt.bar(x + i * width, mean_weights_all[:, i],
            width=width, label=ticker)

plt.xticks(x + width * (len(tickers) - 1) / 2, agent_names, rotation=45, ha='right')
plt.ylabel('Средний вес в портфеле')
plt.title('Средние веса активов по агентам')
plt.legend(loc='best', ncol=5)
plt.grid(True, axis='y', alpha=0.5)
plt.tight_layout()
plt.show()

```


    
![png](main_files/main_19_0.png)
    



```python
# Эволюция Q / mu после обучения на train для всех агентов

for agent_proto in agents:
    # пропускаем Equal Weight (нет Q) и Min-Variance (нет Q/mu)
    if isinstance(agent_proto, EqualWeightAgent) or isinstance(agent_proto, MinimumVarianceAgent):
        continue

    # создаю агента того же типа
    if isinstance(agent_proto, SoftmaxPortfolioAgent):
        agent = SoftmaxPortfolioAgent(k=len(tickers), tau=agent_proto.tau)
    elif isinstance(agent_proto, ConstantAlphaPortfolioAgent):
        agent = ConstantAlphaPortfolioAgent(k=len(tickers),
                                            alpha=agent_proto.alpha,
                                            tau=agent_proto.tau)
    elif isinstance(agent_proto, UCBRiskPortfolioAgent):
        agent = UCBRiskPortfolioAgent(k=len(tickers),
                                      c=agent_proto.c,
                                      risk_penalty=agent_proto.risk_penalty)
    elif isinstance(agent_proto, ThompsonSamplingPortfolioAgent):
        agent = ThompsonSamplingPortfolioAgent(k=len(tickers), tau=agent_proto.tau)
    else:
        continue

    # 1) прогрев на train (обновляем состояния, но историю не сохраняем)
    _ = run_portfolio_backtest(
        agent,
        train_returns,
        transaction_cost=0.0,
        rebalance_freq=1
    )

    # 2) снимаем историю Q / mu на test
    Q_hist = run_agent_with_Q_history(agent, test_returns)
    dates = test_returns.index

    plt.figure(figsize=(14, 6))
    for i, ticker in enumerate(tickers):
        plt.plot(dates, Q_hist[:, i], label=ticker, linewidth=1.5)

    plt.xlabel('Дата')
    plt.ylabel('Оценка (Q или mu)')
    plt.title(f'Эволюция оценок после обучения: {agent.get_name()}')
    plt.legend(loc='best', ncol=5)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

```


    
![png](main_files/main_20_0.png)
    



    
![png](main_files/main_20_1.png)
    



    
![png](main_files/main_20_2.png)
    



    
![png](main_files/main_20_3.png)
    



    
![png](main_files/main_20_4.png)
    



    
![png](main_files/main_20_5.png)
    



```python
# 1) создаём агента
agent_ts = ThompsonSamplingPortfolioAgent(k=len(tickers), tau=1.0)

# 2) обучаем на train
_ = run_portfolio_backtest(
    agent_ts,
    train_returns,
    transaction_cost=0.0,
    rebalance_freq=1
)

# 3) дообучение на test 
_ = run_agent_with_Q_history(agent_ts, test_returns)

# 4) теперь строим posterior
mus = agent_ts.mu
precisions = agent_ts.precision

x = np.linspace(-2, 2, 400)
plt.figure(figsize=(10, 5))

for i, ticker in enumerate(tickers):
    sigma = 1.0 / np.sqrt(precisions[i] + 1e-5)
    y = 1.0 / (np.sqrt(2 * np.pi) * sigma) * np.exp(-0.5 * ((x - mus[i]) / sigma) ** 2)
    plt.plot(x, y, label=ticker)

plt.xlabel('Доходность (%)')
plt.ylabel('Плотность')
plt.title('Posterior распределения для Thompson Sampling (train + test, конец периода)')
plt.legend(loc='best', ncol=3)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

```


    
![png](main_files/main_21_0.png)
    


## 9. Метрики стратегий


```python
metrics_list = []

for name, res in portfolio_results.items():
    m = calculate_metrics(res['returns'])
    m['Стратегия'] = name
    m['Средние издержки'] = np.mean(res['costs']) if len(res['costs']) > 0 else 0.0
    metrics_list.append(m)

metrics_df = pd.DataFrame(metrics_list)
metrics_df = metrics_df[['Стратегия', 'Общая доходность', 'Средняя доходность',
                         'Волатильность', 'Sharpe Ratio', 'Sortino Ratio',
                         'Max Drawdown', 'Win Rate', 'Средние издержки']]
metrics_df = metrics_df.sort_values('Sharpe Ratio', ascending=False).reset_index(drop=True)

print('Метрики (test период):')
print(metrics_df.to_string(index=False))
```

    Метрики (test период):
                    Стратегия  Общая доходность  Средняя доходность  Волатильность  Sharpe Ratio  Sortino Ratio  Max Drawdown  Win Rate  Средние издержки
                 Equal Weight         10.351980            0.102495       0.449654      3.618459       5.150526   -720.441782 63.366337          0.000000
            Softmax (tau=1.0)         10.420728            0.103176       0.454423      3.604261       5.147051   -704.944391 63.366337          0.000004
    UCB-Risk (c=2.0, lam=0.1)         10.349660            0.102472       0.452299      3.596490       5.174953   -722.464646 63.366337          0.000008
            Thompson Sampling         10.377411            0.102747       0.454508      3.588614       5.135274   -703.652308 63.366337          0.000147
            Softmax (tau=0.5)         10.484831            0.103810       0.459218      3.588574       5.146860   -691.221110 64.356436          0.000007
    UCB-Risk (c=2.0, lam=0.5)         10.011602            0.099125       0.443662      3.546745       5.216830   -797.057958 63.366337          0.000033
          Min-Variance (w=30)          8.504349            0.084201       0.405886      3.293184       4.258612  -2660.519286 62.376238          0.000457
       Constant-Alpha (a=0.1)          9.575154            0.094804       0.462008      3.257428       4.529233   -536.007984 65.346535          0.000180



```python
# Анализ частоты ребалансировки для всех агентов

rebalance_options = [1, 5, 10, 20]  # дни
k = len(tickers)

all_rebalance_results = []

for agent_proto in agents:
    agent_name_base = agent_proto.get_name()
    for freq in rebalance_options:
        # создаю нового агента того же типа с теми же параметрами
        name = agent_proto.get_name()
        if isinstance(agent_proto, SoftmaxPortfolioAgent):
            agent = SoftmaxPortfolioAgent(k, tau=agent_proto.tau)
        elif isinstance(agent_proto, ConstantAlphaPortfolioAgent):
            agent = ConstantAlphaPortfolioAgent(k, alpha=agent_proto.alpha, tau=agent_proto.tau)
        elif isinstance(agent_proto, UCBRiskPortfolioAgent):
            agent = UCBRiskPortfolioAgent(k, c=agent_proto.c, risk_penalty=agent_proto.risk_penalty)
        elif isinstance(agent_proto, ThompsonSamplingPortfolioAgent):
            agent = ThompsonSamplingPortfolioAgent(k, tau=agent_proto.tau)
        elif isinstance(agent_proto, EqualWeightAgent):
            agent = EqualWeightAgent(k)
        else:
            agent = MinimumVarianceAgent(k, window=agent_proto.window)
        
        _ = run_portfolio_backtest(
            agent,
            train_returns,
            transaction_cost=0.0,
            rebalance_freq=1
        )
        
        # теперь тест на test
        res = run_portfolio_backtest(
            agent,
            test_returns,
            transaction_cost=0.003,
            rebalance_freq=freq
        )
        
        metrics = calculate_metrics(res['returns'])
        metrics['Стратегия'] = agent_name_base
        metrics['rebalance_freq'] = freq
        metrics['Средние издержки'] = np.mean(res['costs']) if len(res['costs']) > 0 else 0.0

        all_rebalance_results.append(metrics)

rebalance_all_df = pd.DataFrame(all_rebalance_results)
rebalance_all_df = rebalance_all_df[
    ['Стратегия', 'rebalance_freq', 'Общая доходность', 'Средняя доходность',
     'Волатильность', 'Sharpe Ratio', 'Sortino Ratio',
     'Max Drawdown', 'Win Rate', 'Средние издержки']
].sort_values(['Стратегия', 'rebalance_freq']).reset_index(drop=True)

print("Влияние частоты ребалансировки для всех агентов (test период):")
print(rebalance_all_df.to_string(index=False))

```

    Влияние частоты ребалансировки для всех агентов (test период):
                    Стратегия  rebalance_freq  Общая доходность  Средняя доходность  Волатильность  Sharpe Ratio  Sortino Ratio  Max Drawdown  Win Rate  Средние издержки
       Constant-Alpha (a=0.1)               1          9.575154            0.094804       0.462008      3.257428       4.529233   -536.007984 65.346535      1.799772e-04
       Constant-Alpha (a=0.1)               5          9.589348            0.094944       0.461987      3.262410       4.536286   -535.768572 65.346535      3.943950e-05
       Constant-Alpha (a=0.1)              10          9.591211            0.094962       0.461990      3.263019       4.537054   -535.768572 65.346535      2.099860e-05
       Constant-Alpha (a=0.1)              20          9.592271            0.094973       0.461986      3.263412       4.537643   -535.768572 65.346535      1.050214e-05
                 Equal Weight               1         10.351980            0.102495       0.449654      3.618459       5.150526   -720.441782 63.366337      0.000000e+00
                 Equal Weight               5         10.351980            0.102495       0.449654      3.618459       5.150526   -720.441782 63.366337      0.000000e+00
                 Equal Weight              10         10.351980            0.102495       0.449654      3.618459       5.150526   -720.441782 63.366337      0.000000e+00
                 Equal Weight              20         10.351980            0.102495       0.449654      3.618459       5.150526   -720.441782 63.366337      0.000000e+00
          Min-Variance (w=30)               1          8.504349            0.084201       0.405886      3.293184       4.258612  -2660.519286 62.376238      4.566372e-04
          Min-Variance (w=30)               5          8.543386            0.084588       0.405872      3.308417       4.277772  -2624.825649 62.376238      7.013210e-05
          Min-Variance (w=30)              10          8.546943            0.084623       0.405870      3.309808       4.279228  -2624.266470 62.376238      3.490963e-05
          Min-Variance (w=30)              20          8.548892            0.084642       0.405862      3.310629       4.280572  -2624.266470 62.376238      1.561407e-05
            Softmax (tau=0.5)               1         10.484831            0.103810       0.459218      3.588574       5.146860   -691.221110 64.356436      7.440490e-06
            Softmax (tau=0.5)               5         10.485417            0.103816       0.459217      3.588779       5.147153   -691.195929 64.356436      1.643368e-06
            Softmax (tau=0.5)              10         10.485492            0.103817       0.459217      3.588804       5.147185   -691.195929 64.356436      8.971617e-07
            Softmax (tau=0.5)              20         10.485539            0.103817       0.459217      3.588821       5.147212   -691.195929 64.356436      4.323952e-07
            Softmax (tau=1.0)               1         10.420728            0.103176       0.454423      3.604261       5.147051   -704.944391 63.366337      3.701295e-06
            Softmax (tau=1.0)               5         10.421020            0.103178       0.454423      3.604364       5.147197   -704.931188 63.366337      8.149665e-07
            Softmax (tau=1.0)              10         10.421057            0.103179       0.454423      3.604376       5.147213   -704.931188 63.366337      4.430530e-07
            Softmax (tau=1.0)              20         10.421080            0.103179       0.454423      3.604385       5.147227   -704.931188 63.366337      2.138718e-07
            Thompson Sampling               1         10.166579            0.100659       0.453889      3.520501       5.025838   -775.312833 63.366337      1.503481e-04
            Thompson Sampling               5         10.586645            0.104818       0.455498      3.653006       5.227141   -708.525465 63.366337      3.074185e-05
            Thompson Sampling              10         10.501271            0.103973       0.456276      3.617369       5.155605   -699.866730 65.346535      1.499600e-05
            Thompson Sampling              20         10.274169            0.101724       0.455409      3.545878       5.022195   -757.116075 63.366337      8.655199e-06
    UCB-Risk (c=2.0, lam=0.1)               1         10.349660            0.102472       0.452299      3.596490       5.174953   -722.464646 63.366337      7.576987e-06
    UCB-Risk (c=2.0, lam=0.1)               5         10.350254            0.102478       0.452298      3.596704       5.175266   -722.445599 63.366337      1.698423e-06
    UCB-Risk (c=2.0, lam=0.1)              10         10.350312            0.102478       0.452299      3.596723       5.175293   -722.445599 63.366337      1.121283e-06
    UCB-Risk (c=2.0, lam=0.1)              20         10.350367            0.102479       0.452299      3.596744       5.175325   -722.445599 63.366337      5.735463e-07
    UCB-Risk (c=2.0, lam=0.5)               1         10.011602            0.099125       0.443662      3.546745       5.216830   -797.057958 63.366337      3.346664e-05
    UCB-Risk (c=2.0, lam=0.5)               5         10.014170            0.099150       0.443657      3.547697       5.218224   -796.996300 63.366337      8.039793e-06
    UCB-Risk (c=2.0, lam=0.5)              10         10.014451            0.099153       0.443658      3.547789       5.218361   -796.996300 63.366337      5.267018e-06
    UCB-Risk (c=2.0, lam=0.5)              20         10.014728            0.099156       0.443658      3.547890       5.218521   -796.996300 63.366337      2.521975e-06



```python
# частоты ребалансировки, которые тестировали
rebalance_frequencies = [1, 5, 10, 20]

# создаём два subplot'а рядом
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# получаем список уникальных агентов
agents_list = rebalance_all_df['Стратегия'].unique()

# для каждого агента собираем данные
for agent_name in agents_list:
    returns_by_freq = []
    sharpe_by_freq = []
    
    #  собираем данные
    for freq in rebalance_frequencies:
        # ищем строку в rebalance_all_df с этим агентом и частотой
        row = rebalance_all_df[(rebalance_all_df['Стратегия'] == agent_name) & 
                                (rebalance_all_df['rebalance_freq'] == freq)]
        
        if not row.empty:
            returns_by_freq.append(row['Общая доходность'].values[0])
            sharpe_by_freq.append(row['Sharpe Ratio'].values[0])
    
    #  рисуем с разными параметрами для Equal Weight
    if agent_name == 'Equal Weight':
        # левый график: доходность (жирная оранжевая линия)
        axes[0].plot(rebalance_frequencies, returns_by_freq, 
                     marker='s', label=agent_name, linewidth=4, 
                     markersize=10, color='black', zorder=10)
        # правый график: Sharpe Ratio
        axes[1].plot(rebalance_frequencies, sharpe_by_freq, 
                     marker='s', label=agent_name, linewidth=4, 
                     markersize=10, color='black', zorder=10)
    else:
        # левый график: доходность (обычная линия)
        axes[0].plot(rebalance_frequencies, returns_by_freq, 
                     marker='o', label=agent_name, linewidth=2, markersize=6)
        # правый график: Sharpe Ratio
        axes[1].plot(rebalance_frequencies, sharpe_by_freq, 
                     marker='o', label=agent_name, linewidth=2, markersize=6)

# настройки левого графика
axes[0].set_xlabel('Частота ребалансировки (дней)')
axes[0].set_ylabel('Общая доходность (%)')
axes[0].set_title('Доходность в зависимости от частоты ребалансировки')
axes[0].grid(True, alpha=0.3)
axes[0].legend(loc='best')
axes[0].set_xticks(rebalance_frequencies)

# настройки правого графика
axes[1].set_xlabel('Частота ребалансировки (дней)')
axes[1].set_ylabel('Sharpe Ratio')
axes[1].set_title('Sharpe Ratio в зависимости от частоты ребалансировки')
axes[1].grid(True, alpha=0.3)
axes[1].legend(loc='best')
axes[1].set_xticks(rebalance_frequencies)

plt.tight_layout()
plt.show()

```


    
![png](main_files/main_25_0.png)
    


## 10. Преимущество над равновзвешенным портфелем


```python
## Превосходство агентов над равновзвешенным портфелем

baseline_name = 'Equal Weight'
baseline_cumulative = np.cumsum(portfolio_results[baseline_name]['returns'])

plt.figure(figsize=(14, 7))

for name, res in portfolio_results.items():
    if name == baseline_name:
        continue  # baseline сам с собой не сравниваем
    
    agent_cumulative = np.cumsum(res['returns'])
    # разница = доходность агента - доходность baseline
    difference = agent_cumulative - baseline_cumulative
    
    plt.plot(test_returns.index, difference, label=name, linewidth=2)

# горизонтальная линия на нуле = уровень baseline
plt.axhline(0, color='black', linestyle='--', linewidth=1.5, 
            label='Equal Weight (baseline)', alpha=0.7)

plt.xlabel('Дата')
plt.ylabel('Разница с Equal Weight (%)')
plt.title('Насколько агенты обгоняют/отстают от равновзвешенного портфеля')
plt.legend(loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

```


    
![png](main_files/main_27_0.png)
    

