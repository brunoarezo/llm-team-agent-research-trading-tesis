import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (0, 22, "int"),
    "k_atr": (0.3, 3.0, "float"),
    "atr_len": (5, 30, "int"),
    "lb": (3, 30, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, hora_ini, k_atr, atr_len, lb, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Retorno de la barra (open->close, causal: solo datos de la barra ya cerrada)
    bar_return = (close - df["open"]) / df["open"]

    # True range y ATR de volatilidad reciente, calculado con barras PREVIAS
    # (shift(1)) para no comparar la barra contra sí misma.
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(atr_len, min_periods=atr_len).mean().shift(1)

    # Mínimo de las `lb` barras ANTERIORES (no incluye la barra actual),
    # para poder comparar el cierre actual contra él sin ser trivialmente
    # imposible (si incluyera la barra actual, close < min(incluye close)
    # nunca se cumple).
    rolling_min_prev = low.shift(1).rolling(lb, min_periods=lb).min()

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["true_range"] = true_range
    out["atr"] = atr
    out["rolling_min_prev"] = rolling_min_prev
    out["hour"] = hour
    out["abs_return_over_atr"] = bar_return.abs() / atr
    return out


def generate_signals(df, hora_ini, k_atr, atr_len, lb, hold_bars):
    ind = indicators(df, hora_ini, k_atr, atr_len, lb, hold_bars)
    close = df["close"]
    prev_close = close.shift(1)

    hour_ok = (ind["hour"] >= hora_ini) & (ind["hour"] < hora_ini + 2)
    move_ok = (ind["bar_return"] < 0) & (ind["bar_return"].abs() > k_atr * ind["atr"])
    sweep_ok = close < ind["rolling_min_prev"]

    raw_signal = (hour_ok & move_ok & sweep_ok).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_ref_close = None
    bars_in_trade = 0

    close_vals = close.values
    prev_close_vals = prev_close.values
    raw_vals = raw_signal.values

    for i in range(n):
        if not in_position:
            if raw_vals[i] and not np.isnan(prev_close_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_ref_close = prev_close_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if close_vals[i] > entry_ref_close or bars_in_trade >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                entry_ref_close = None
                bars_in_trade = 0

    return entries, exits