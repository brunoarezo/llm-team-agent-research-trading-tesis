import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 28, "int"),
    "caida_n": (3, 12, "int"),
    "k_caida": (1.5, 3.5, "float"),
    "ma_n": (200, 700, "int"),
    "k_target": (0.8, 2.5, "float"),
    "hold_max": (12, 72, "int"),
}


def indicators(df, atr_n, caida_n, k_caida, ma_n, k_target, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    roll_high = high.rolling(caida_n, min_periods=caida_n).max()
    roll_low = low.rolling(caida_n, min_periods=caida_n).min()

    caida = (roll_high - close) / atr

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    barrido = (low == roll_low).astype(float)

    rango = (high - low).replace(0, np.nan)
    absorcion = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["caida"] = caida
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["ma"] = ma
    out["barrido"] = barrido
    out["absorcion"] = absorcion
    return out


def generate_signals(df, atr_n, caida_n, k_caida, ma_n, k_target, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, atr_n, caida_n, k_caida, ma_n, k_target, hold_max)
    atr = ind["atr"]
    caida = ind["caida"]
    ma = ind["ma"]
    barrido = ind["barrido"]
    absorcion = ind["absorcion"]

    cond_caida = caida >= k_caida
    cond_estructura = close > ma
    cond_barrido = barrido == 1.0
    cond_absorcion = absorcion >= 0.25

    valid = atr.notna() & ma.notna() & caida.notna() & absorcion.notna()

    entries = (
        cond_caida
        & cond_estructura
        & cond_barrido
        & cond_absorcion
        & valid
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    ma_vals = ma.values
    atr_vals = atr.values
    entry_idx = np.where(entries.values)[0]

    k_stop = 1.0  # riesgo fijo de cola, no libre: derivado de k_target para mantener 5 parámetros

    in_position = False
    pos_entry_i = -1
    pos_entry_price = np.nan
    pos_entry_atr = np.nan

    exits_arr = np.zeros(n, dtype=bool)
    entries_arr = entries.values.copy()

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                pos_entry_i = i
                pos_entry_price = close_vals[i]
                pos_entry_atr = atr_vals[i]
        else:
            target = pos_entry_price + k_target * pos_entry_atr
            stop = pos_entry_price - k_stop * pos_entry_atr
            bars_held = i - pos_entry_i
            hit_target = close_vals[i] >= target
            hit_stop = close_vals[i] <= stop
            hit_time = bars_held >= hold_max
            broke_ma = (not np.isnan(ma_vals[i])) and (close_vals[i] < ma_vals[i])

            if hit_target or hit_stop or hit_time or broke_ma:
                exits_arr[i] = True
                in_position = False
                entries_arr[i] = False

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits