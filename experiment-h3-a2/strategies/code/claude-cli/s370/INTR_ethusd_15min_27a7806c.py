import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (0, 10, "int"),
    "ancho_horas": (1, 6, "int"),
    "n_ref": (4, 40, "int"),
    "hold_bars": (2, 40, "int"),
    "tp_mult": (0.5, 5.0, "float"),
}


def _session_params(df, hora_ini, ancho_horas, n_ref):
    idx = df.index
    weekday = idx.weekday
    hour = idx.hour

    hora_fin = (hora_ini + ancho_horas) % 24
    if hora_fin > hora_ini:
        in_window = (hour >= hora_ini) & (hour < hora_fin)
    else:
        in_window = (hour >= hora_ini) | (hour < hora_fin)

    is_mon_thu = (weekday == 0) | (weekday == 3)
    window_day = in_window & is_mon_thu

    close_ref = df["close"].shift(n_ref)
    retro_contenido = df["close"] < close_ref

    rng = (df["high"] - df["low"]).rolling(window=n_ref, min_periods=n_ref).mean()

    return window_day, retro_contenido, rng


def indicators(df, hora_ini, ancho_horas, n_ref, hold_bars, tp_mult):
    window_day, retro_contenido, rng = _session_params(df, hora_ini, ancho_horas, n_ref)

    out = pd.DataFrame(index=df.index)
    out["window_day"] = window_day.astype(float)
    out["close_ref"] = df["close"].shift(n_ref)
    out["retro_contenido"] = retro_contenido.astype(float)
    out["rango_medio"] = rng
    out["dia"] = df.index.normalize()
    return out


def generate_signals(df, hora_ini, ancho_horas, n_ref, hold_bars, tp_mult):
    n = len(df)
    window_day, retro_contenido, rng = _session_params(df, hora_ini, ancho_horas, n_ref)

    candidato = window_day & retro_contenido

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dia = df.index.normalize()
    dia_vals = dia.values
    cand_vals = candidato.values
    close_vals = df["close"].values
    rng_vals = rng.values

    last_day_entered = None
    entry_idx = None
    entry_price = None
    entry_rng = None

    for i in range(n):
        if entry_idx is not None:
            bars_held = i - entry_idx
            ret = (close_vals[i] / entry_price) - 1.0
            tp_level = tp_mult * (entry_rng / entry_price) if entry_rng and entry_price else np.inf
            hit_tp = (not math.isnan(tp_level)) and (ret >= tp_level)
            if bars_held >= hold_bars or hit_tp:
                exits.iloc[i] = True
                entry_idx = None
                entry_price = None
                entry_rng = None
            continue

        if cand_vals[i] and (last_day_entered is None or dia_vals[i] != last_day_entered):
            if not math.isnan(rng_vals[i]) and not math.isnan(close_vals[i]):
                entries.iloc[i] = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_rng = rng_vals[i]
                last_day_entered = dia_vals[i]

    if entry_idx is not None and n > 0:
        exits.iloc[n - 1] = True

    return entries, exits