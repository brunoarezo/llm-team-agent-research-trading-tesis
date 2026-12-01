import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_slow": (50, 300, "int"),
    "n_fast": (5, 40, "int"),
    "n_exit": (5, 50, "int"),
    "max_bars": (10, 120, "int"),
}


def indicators(df, n_slow, n_fast, n_exit, max_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_slow = close.rolling(n_slow).mean()
    sma_fast = close.rolling(n_fast).mean()
    prev_low = low.shift(1)
    # Máximo de estructura previa (excluye la barra actual) usado para detectar
    # la recuperación de máximo reciente sin usar información futura.
    rolling_max_exit = high.shift(1).rolling(n_exit).max()

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["prev_low"] = prev_low
    out["rolling_max_exit"] = rolling_max_exit
    return out


def generate_signals(df, n_slow, n_fast, n_exit, max_bars):
    ind = indicators(df, n_slow, n_fast, n_exit, max_bars)

    close = df["close"].to_numpy()
    sma_slow = ind["sma_slow"].to_numpy()
    sma_fast = ind["sma_fast"].to_numpy()
    prev_low = ind["prev_low"].to_numpy()
    rolling_max_exit = ind["rolling_max_exit"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if np.isnan(sma_slow[i]) or np.isnan(sma_fast[i]):
            continue

        if in_position:
            bars_in_trade += 1

            exit_recovery = (not np.isnan(rolling_max_exit[i])) and (
                close[i] > rolling_max_exit[i]
            )
            exit_time = bars_in_trade >= max_bars
            exit_trend = close[i] < sma_slow[i]

            if exit_recovery or exit_time or exit_trend:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            cond_trend = close[i] > sma_slow[i]
            cond_pullback = close[i] < sma_fast[i]
            cond_confirm = (not np.isnan(prev_low[i])) and (close[i] < prev_low[i])

            if cond_trend and cond_pullback and cond_confirm:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s