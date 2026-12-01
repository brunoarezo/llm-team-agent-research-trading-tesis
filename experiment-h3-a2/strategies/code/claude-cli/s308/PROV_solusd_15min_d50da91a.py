import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),          # ventana ATR
    "caida_n": (2, 8, "int"),         # barras del tramo de caida (barrido de liquidaciones)
    "k_caida": (1.0, 4.0, "float"),   # desplazamiento minimo, en ATR, para considerar caida brusca
    "act_min": (1.1, 4.0, "float"),   # expansion minima de volumen respecto a su media
    "k_target": (0.5, 3.0, "float"),  # objetivo de salida en ATR (y magnitud simetrica del stop)
}

_VOL_N = 20     # ventana fija para la media de volumen (no es parametro libre)
_HOLD_MAX = 6   # barras maximas en posicion (~1.5h en 15min), constante fija


def indicators(df, atr_n, caida_n, k_caida, act_min, k_target):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    ret = (close - close.shift(caida_n)) / atr

    vol_media = volume.rolling(_VOL_N, min_periods=_VOL_N).mean().shift(1)
    act = volume / vol_media

    # minimo del tramo [t-caida_n, t] incluyendo la barra actual, sin mirar al futuro
    roll_low_min = low.rolling(caida_n + 1, min_periods=caida_n + 1).min()
    barrido_reciente = (low == roll_low_min)

    bar_range = (high - low).replace(0, np.nan)
    absorcion = (close - low) / bar_range  # posicion del cierre dentro del rango de la barra

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret_atr": ret,
            "act": act,
            "roll_low_min": roll_low_min,
            "barrido_reciente": barrido_reciente.astype(float),
            "absorcion": absorcion,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, caida_n, k_caida, act_min, k_target):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    ind = indicators(df, atr_n, caida_n, k_caida, act_min, k_target)
    atr = ind["atr"]
    ret = ind["ret_atr"]
    act = ind["act"]
    roll_low_min = ind["roll_low_min"]
    absorcion = ind["absorcion"]

    valid = atr.notna() & ret.notna() & act.notna() & roll_low_min.notna() & absorcion.notna()

    cond_caida = ret <= -k_caida
    cond_actividad = act >= act_min
    cond_barrido = (low == roll_low_min)
    cond_absorcion = absorcion > 0.15

    raw_entry = valid & cond_caida & cond_actividad & cond_barrido & cond_absorcion

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_held = 0

    close_vals = close.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_pos:
            if raw_entry_vals[i]:
                in_pos = True
                entry_price = close_vals[i]
                entry_atr = atr.iloc[i]
                bars_held = 0
                entries.iloc[i] = True
        else:
            bars_held += 1
            c = close_vals[i]
            target_hit = c >= entry_price + k_target * entry_atr
            stop_hit = c <= entry_price - k_target * entry_atr
            time_hit = bars_held >= _HOLD_MAX

            if target_hit or stop_hit or time_hit:
                exits.iloc[i] = True
                in_pos = False
                entry_price = 0.0
                entry_atr = 0.0
                bars_held = 0

    return entries, exits