import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (30, 120, "int"),
    "fast_ma": (5, 30, "int"),
    "mom_lookback": (5, 40, "int"),
    "stop_atr": (1.5, 6.0, "float"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, slow_ma, fast_ma, mom_lookback, stop_atr, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    slow_ma_line = close.rolling(slow_ma).mean()
    fast_ma_line = close.rolling(fast_ma).mean()

    momentum = close.pct_change(mom_lookback)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    trend_up = close > slow_ma_line
    momentum_positive = momentum > 0

    out = pd.DataFrame(
        {
            "slow_ma_line": slow_ma_line,
            "fast_ma_line": fast_ma_line,
            "momentum": momentum,
            "atr14": atr14,
            "trend_up": trend_up.astype(float),
            "momentum_positive": momentum_positive.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, slow_ma, fast_ma, mom_lookback, stop_atr, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    slow_ma_line = close.rolling(slow_ma).mean()
    fast_ma_line = close.rolling(fast_ma).mean()

    momentum = close.pct_change(mom_lookback)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    trend_up = close > slow_ma_line
    momentum_positive = momentum > 0

    condition = trend_up & momentum_positive
    condition_prev = condition.shift(1).fillna(False)

    # Entrada: cruce de "falso" a "verdadero" en la condición combinada.
    entries_raw = condition & (~condition_prev)
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    running_max_close = -np.inf

    close_vals = close.values
    fast_ma_vals = fast_ma_line.values
    atr_vals = atr14.values
    entries_raw_vals = entries_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                # Requiere ATR e indicadores válidos para poder gestionar la salida.
                if not np.isnan(atr_vals[i]) and not np.isnan(fast_ma_vals[i]):
                    entries_arr[i] = True
                    in_position = True
                    entry_idx = i
                    running_max_close = close_vals[i]
        else:
            running_max_close = max(running_max_close, close_vals[i])
            bars_held = i - entry_idx

            exit_fast_ma = (not np.isnan(fast_ma_vals[i])) and (close_vals[i] < fast_ma_vals[i])

            trailing_stop_level = running_max_close - stop_atr * atr_vals[i] if not np.isnan(atr_vals[i]) else -np.inf
            exit_trailing = close_vals[i] < trailing_stop_level

            exit_time = bars_held >= max_hold

            if exit_fast_ma or exit_trailing or exit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = None
                running_max_close = -np.inf

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits