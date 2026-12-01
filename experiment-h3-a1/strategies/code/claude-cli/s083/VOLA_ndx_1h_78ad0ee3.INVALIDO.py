import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "look_n": (10, 40, "int"),      # ventana para minimo previo, volumen medio y SMA de salida
    "seq_n": (2, 8, "int"),         # longitud minima de la racha de cierres decrecientes
    "vol_mult": (0.3, 1.5, "float"),# umbral de contraccion de volumen en la ultima barra
    "tgt_atr": (0.5, 4.0, "float"), # objetivo de beneficio en multiplos de ATR(14)
    "hold_max": (5, 40, "int"),     # barras maximas en posicion
}


def _consec_true(mask):
    # longitud de la racha de True consecutivos terminando en cada fila (causal)
    arr = mask.values.astype(bool)
    out = np.zeros(len(arr), dtype=int)
    run = 0
    for i in range(len(arr)):
        if arr[i]:
            run += 1
        else:
            run = 0
        out[i] = run
    return pd.Series(out, index=mask.index)


def indicators(df, look_n, seq_n, vol_mult, tgt_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # minimo de las look_n barras PREVIAS (no incluye la barra actual)
    rolling_low_prev = low.shift(1).rolling(look_n).min()

    # racha de cierres decrecientes que termina en la barra actual
    decreasing_run = _consec_true(close.diff() < 0)

    # volumen medio de las look_n barras previas (no incluye la actual)
    avg_vol_prev = volume.shift(1).rolling(look_n).mean()
    vol_ratio = volume / avg_vol_prev

    # posicion del cierre dentro del rango de su propia barra
    bar_range = (high - low).replace(0, np.nan)
    range_position = (close - low) / bar_range

    # media movil de look_n barras (para la salida por recuperacion)
    sma = close.rolling(look_n).mean()

    # ATR(14) causal
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_low_prev"] = rolling_low_prev
    out["decreasing_run"] = decreasing_run
    out["vol_ratio"] = vol_ratio
    out["range_position"] = range_position
    out["sma"] = sma
    out["atr14"] = atr14
    return out


def generate_signals(df, look_n, seq_n, vol_mult, tgt_atr, hold_max):
    close = df["close"]
    ind = indicators(df, look_n, seq_n, vol_mult, tgt_atr, hold_max)

    cond_breakdown = close < ind["rolling_low_prev"]
    cond_seq = ind["decreasing_run"] >= seq_n
    cond_vol = ind["vol_ratio"] < vol_mult
    cond_upper_third = ind["range_position"] > (2.0 / 3.0)

    raw_entries = (cond_breakdown & cond_seq & cond_vol & cond_upper_third).fillna(False)

    sma = ind["sma"]
    atr14 = ind["atr14"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_price = np.nan
    bars_held = 0

    close_vals = close.values
    sma_vals = sma.values
    atr_vals = atr14.values
    raw_vals = raw_entries.values

    for i in range(n):
        if in_pos:
            bars_held += 1
            price = close_vals[i]
            sma_i = sma_vals[i]
            atr_i = atr_vals[i]

            cond_recover = (not math.isnan(sma_i)) and price >= sma_i
            cond_target = (not math.isnan(atr_i)) and price >= entry_price + tgt_atr * atr_i
            cond_hold = bars_held >= hold_max

            if cond_recover or cond_target or cond_hold:
                exits.iloc[i] = True
                in_pos = False
                entry_price = np.nan
                bars_held = 0
                continue

        if (not in_pos) and raw_vals[i]:
            entries.iloc[i] = True
            in_pos = True
            entry_price = close_vals[i]
            bars_held = 0

    return entries, exits