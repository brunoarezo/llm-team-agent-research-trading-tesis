import numpy as np
import pandas as pd

PARAM_SPACE = {
    "drop_n": (2, 10, "int"),        # barras atrás para medir la caída
    "k_atr": (0.5, 4.0, "float"),    # múltiplo de ATR que define "caída de pánico"
    "atr_n": (5, 30, "int"),         # ventana del ATR
    "ma_len": (20, 100, "int"),      # media móvil de tendencia mayor (filtro + salida)
    "hold_max": (3, 30, "int"),      # barras máximas en posición
}


def indicators(df, drop_n, k_atr, atr_n, ma_len, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    close_lag = close.shift(drop_n)
    drop = close_lag - close
    threshold = k_atr * atr

    bar_range = (high - low)
    bar_range_safe = bar_range.replace(0.0, np.nan)
    lower_third_level = low + bar_range_safe / 3.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma"] = ma
    out["close_lag"] = close_lag
    out["drop"] = drop
    out["threshold"] = threshold
    out["lower_third_level"] = lower_third_level
    return out


def generate_signals(df, drop_n, k_atr, atr_n, ma_len, hold_max):
    ind = indicators(df, drop_n, k_atr, atr_n, ma_len, hold_max)

    close = df["close"]

    cond_drop = ind["drop"] > ind["threshold"]
    cond_trend = close > ind["ma"]
    cond_lower_third = close <= ind["lower_third_level"]

    raw_entry = (cond_drop & cond_trend & cond_lower_third).fillna(False)
    raw_entry_arr = raw_entry.to_numpy(dtype=bool, copy=True)

    ma_arr = ind["ma"].to_numpy(dtype=float, copy=True)
    close_arr = close.to_numpy(dtype=float, copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_cond = False

            ma_val = ma_arr[i]
            if not np.isnan(ma_val) and close_arr[i] > ma_val:
                exit_cond = True
            if bars_in_trade >= hold_max:
                exit_cond = True

            if exit_cond:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s