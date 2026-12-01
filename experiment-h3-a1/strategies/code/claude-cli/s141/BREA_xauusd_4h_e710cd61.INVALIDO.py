import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "squeeze_n": (10, 60, "int"),
    "squeeze_k": (0.5, 3.0, "float"),
    "atr_stop": (1.0, 5.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n).mean()


def indicators(df, atr_n, squeeze_n, squeeze_k, atr_stop, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr = _atr(df, atr_n)

    # Rango de compresion evaluado con barras ESTRICTAMENTE anteriores a la
    # actual (shift(1) antes del rolling), para no comparar el breakout con
    # una ventana que incluya su propio maximo.
    range_high_prev = high.shift(1).rolling(squeeze_n).max()
    range_low_prev = low.shift(1).rolling(squeeze_n).min()
    rolling_range_prev = range_high_prev - range_low_prev
    atr_prev = atr.shift(1)
    squeeze_threshold = squeeze_k * atr_prev

    squeeze_ok = rolling_range_prev < squeeze_threshold

    # Nivel de ruptura: maximo de las squeeze_n barras previas a la actual
    # (no incluye la barra actual).
    breakout_level = range_high_prev

    # Trailing stop tipo "chandelier": maximo movil de squeeze_n barras
    # (incluye la barra actual, es informacion ya disponible) menos
    # atr_stop*ATR.
    rolling_high = high.rolling(squeeze_n).max()
    exit_level = rolling_high - atr_stop * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_range_prev"] = rolling_range_prev
    out["squeeze_threshold"] = squeeze_threshold
    out["squeeze_ok"] = squeeze_ok.astype(float)
    out["breakout_level"] = breakout_level
    out["rolling_high"] = rolling_high
    out["exit_level"] = exit_level
    return out


def generate_signals(df, atr_n, squeeze_n, squeeze_k, atr_stop, hold_max):
    ind = indicators(df, atr_n, squeeze_n, squeeze_k, atr_stop, hold_max)
    close = df["close"]

    squeeze_ok = ind["squeeze_ok"].fillna(0).astype(bool)
    breakout_level = ind["breakout_level"]
    exit_level = ind["exit_level"]

    raw_entry = (squeeze_ok & (close > breakout_level)).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    raw_entry_vals = raw_entry.to_numpy()
    close_vals = close.to_numpy()
    exit_level_vals = exit_level.to_numpy()

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries_vals[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            exit_price_ok = not np.isnan(exit_level_vals[i])
            hit_trail = exit_price_ok and close_vals[i] < exit_level_vals[i]
            hit_time = bars_held >= hold_max
            if hit_trail or hit_time:
                exits_vals[i] = True
                in_position = False

    entries[:] = entries_vals
    exits[:] = exits_vals

    return entries, exits