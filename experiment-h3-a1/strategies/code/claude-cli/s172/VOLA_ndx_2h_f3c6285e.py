import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (5, 30, "int"),
    "exp_k": (1.0, 3.0, "float"),
    "close_pos": (0.5, 0.9, "float"),
    "trend_n": (10, 100, "int"),
    "stop_k": (0.5, 3.0, "float"),
}

_HOLD_MAX = 15  # barras máximas en la posición, constante fija (no forma parte del espacio de búsqueda)


def indicators(df, range_n, exp_k, close_pos, trend_n, stop_k):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low

    # media del rango de las range_n barras PREVIAS (excluye la barra actual)
    avg_range = bar_range.shift(1).rolling(window=range_n, min_periods=range_n).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=range_n, min_periods=range_n).mean()

    denom = bar_range.replace(0.0, np.nan)
    close_position = (close - low) / denom

    trend_sma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["atr"] = atr
    out["close_position"] = close_position
    out["trend_sma"] = trend_sma
    return out


def generate_signals(df, range_n, exp_k, close_pos, trend_n, stop_k):
    ind = indicators(df, range_n, exp_k, close_pos, trend_n, stop_k)

    close = df["close"]

    cond_expansion = ind["bar_range"] > (exp_k * ind["avg_range"])
    cond_close_pos = ind["close_position"] > close_pos
    cond_trend = close > ind["trend_sma"]

    raw_entry = (cond_expansion & cond_close_pos & cond_trend).fillna(False).to_numpy()
    close_vals = close.to_numpy()
    atr_vals = ind["atr"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_close = np.nan
    entry_atr = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            stop_level = entry_close - stop_k * entry_atr
            if close_vals[i] < stop_level or bars_since_entry >= _HOLD_MAX:
                exits[i] = True
                in_position = False

        if (not in_position) and raw_entry[i] and not np.isnan(atr_vals[i]) and not np.isnan(close_vals[i]):
            entries[i] = True
            in_position = True
            entry_close = close_vals[i]
            entry_atr = atr_vals[i]
            bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits