import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "squeeze_len": (30, 150, "int"),
    "squeeze_pct": (0.10, 0.45, "float"),
    "breakout_len": (8, 30, "int"),
    "atr_mult_trail": (1.5, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, squeeze_len, squeeze_pct, breakout_len, atr_mult_trail):
    tr = _true_range(df)
    atr = tr.ewm(alpha=1.0 / 14, min_periods=14, adjust=False).mean()

    # ATR de la barra anterior (ya cerrada), evita usar la barra actual en el cálculo de compresión
    atr_prev = atr.shift(1)

    # percentil rolling del ATR previo dentro de su propia ventana, sin mirar el futuro
    squeeze_rank = atr_prev.rolling(squeeze_len, min_periods=squeeze_len).rank(pct=True)

    # máximo de las breakout_len barras ANTERIORES (excluye la barra actual)
    prior_high = df["high"].shift(1).rolling(breakout_len, min_periods=breakout_len).max()

    vol_ma = df["volume"].rolling(24, min_periods=24).mean()

    # máximo de cierres acumulado desde el inicio (sin mirar adelante): usado luego para el trailing
    running_close_max = df["close"].cummax()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["squeeze_rank"] = squeeze_rank
    out["prior_high"] = prior_high
    out["vol_ma"] = vol_ma
    out["running_close_max"] = running_close_max
    return out


def generate_signals(df, squeeze_len, squeeze_pct, breakout_len, atr_mult_trail):
    ind = indicators(df, squeeze_len, squeeze_pct, breakout_len, atr_mult_trail)

    squeeze_cond = ind["squeeze_rank"] <= squeeze_pct
    breakout_cond = df["close"] > ind["prior_high"]
    volume_cond = df["volume"] > ind["vol_ma"]

    entries = (squeeze_cond & breakout_cond & volume_cond).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    max_close_since_entry = -np.inf

    close = df["close"].values
    atr_vals = ind["atr"].values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            max_close_since_entry = max(max_close_since_entry, close[i])
            atr_i = atr_vals[i]
            trail_stop = max_close_since_entry - atr_mult_trail * atr_i if not math.isnan(atr_i) else -np.inf
            bars_held = i - entry_idx

            hit_trail = close[i] < trail_stop
            hit_time = bars_held >= 48

            if hit_trail or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                max_close_since_entry = -np.inf
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            max_close_since_entry = close[i]

    return entries, exits