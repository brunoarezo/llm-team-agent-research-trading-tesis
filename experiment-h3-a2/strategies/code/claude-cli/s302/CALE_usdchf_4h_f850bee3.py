import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 20, "int"),
    "lookback_dias": (1, 4, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _target_day_hour(df, hora_entrada):
    dow = df.index.dayofweek  # jueves = 3
    hour = df.index.hour
    hour_bucket = (hour // 4) * 4
    target_hour = (hora_entrada // 4) * 4
    is_target_bar = (dow == 3) & (hour_bucket == target_hour)
    return is_target_bar


def indicators(df, hora_entrada, lookback_dias, hold_bars, stop_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    bars_per_day = 6  # timeframe 4h -> 6 barras/dia
    lookback_bars = lookback_dias * bars_per_day

    ret_prev = close.shift(1) / close.shift(1 + lookback_bars) - 1.0

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    is_target_bar = _target_day_hour(df, hora_entrada)

    out = pd.DataFrame(index=df.index)
    out["ret_prev_dias"] = ret_prev
    out["atr"] = atr
    out["is_target_bar"] = is_target_bar.astype(float)
    return out


def generate_signals(df, hora_entrada, lookback_dias, hold_bars, stop_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, hora_entrada, lookback_dias, hold_bars, stop_atr, atr_n)
    ret_prev = ind["ret_prev_dias"]
    atr = ind["atr"]
    is_target_bar = ind["is_target_bar"].astype(bool)

    condicion_flujo_pendiente = ret_prev < 0.0

    entries = is_target_bar & condicion_flujo_pendiente & ret_prev.notna() & atr.notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    atr_vals = atr.values

    for i in entry_idx:
        entry_price = close_vals[i]
        stop_price = entry_price - stop_atr * atr_vals[i]
        time_exit = min(i + hold_bars, n - 1)
        exit_i = time_exit
        for j in range(i + 1, time_exit + 1):
            if low_vals[j] <= stop_price:
                exit_i = j
                break
        exits.iloc[exit_i] = True

    return entries, exits