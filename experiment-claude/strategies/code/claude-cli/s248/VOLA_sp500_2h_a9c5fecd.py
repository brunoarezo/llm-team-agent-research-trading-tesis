import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "mult_atr": (1.2, 3.0, "float"),
    "pos_cierre": (0.4, 0.9, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, mult_atr, pos_cierre, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr_prev

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_prev"] = atr_prev
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["is_bearish"] = (close < open_).astype(float)
    out["signal_high"] = high.where(
        (range_ratio > mult_atr) & (close < open_) & (close_pos > pos_cierre)
    )

    return out


def generate_signals(df, atr_n, mult_atr, pos_cierre, hold_bars):
    ind = indicators(df, atr_n, mult_atr, pos_cierre, hold_bars)

    high = df["high"]
    close = df["close"]
    open_ = df["open"]

    range_ratio = ind["range_ratio"]
    close_pos = ind["close_pos"]

    condicion_expansion = range_ratio > mult_atr
    condicion_bajista = close < open_
    condicion_recuperacion = close_pos > pos_cierre

    entries = (
        condicion_expansion & condicion_bajista & condicion_recuperacion
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        signal_high = high_arr[i]
        limite_tiempo = min(i + hold_bars, n - 1)
        salida_asignada = False
        # Busca salida anticipada si el cierre supera el high de la barra de señal
        for j in range(i + 1, limite_tiempo + 1):
            if close_arr[j] > signal_high:
                exits.iloc[j] = True
                salida_asignada = True
                break
        if not salida_asignada:
            exits.iloc[limite_tiempo] = True

    entries = entries & ~exits

    return entries, exits