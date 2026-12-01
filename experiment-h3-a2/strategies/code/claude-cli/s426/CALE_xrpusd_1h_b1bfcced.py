import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "ventana_previa": (3, 16, "int"),
    "caida_min_bps": (50, 450, "float"),
    "hold_horas": (2, 20, "int"),
}


def indicators(df, hora_entrada, ventana_previa, caida_min_bps, hold_horas):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_prev = close / close.shift(ventana_previa) - 1.0

    roll_high = high.rolling(ventana_previa).max()
    roll_low = low.rolling(ventana_previa).min()
    rng = roll_high - roll_low

    pos_en_rango = (close - roll_low) / rng.replace(0, np.nan)

    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_prev"] = ret_prev
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["pos_en_rango"] = pos_en_rango
    out["es_hora_entrada"] = es_hora_entrada
    return out


def generate_signals(df, hora_entrada, ventana_previa, caida_min_bps, hold_horas):
    ind = indicators(df, hora_entrada, ventana_previa, caida_min_bps, hold_horas)
    close = df["close"]

    caida_umbral = -(caida_min_bps / 10000.0)

    cond_caida = ind["ret_prev"] < caida_umbral
    cond_tercio_inferior = ind["pos_en_rango"] <= (1.0 / 3.0)
    cond_hora = ind["es_hora_entrada"]

    entries = (cond_hora & cond_caida & cond_tercio_inferior).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    roll_high_vals = ind["roll_high"].to_numpy()
    close_vals = close.to_numpy()

    for i in entry_idx:
        objetivo = roll_high_vals[i]
        limite = min(i + hold_horas, n - 1)
        salida_idx = limite
        for j in range(i + 1, limite + 1):
            if not np.isnan(objetivo) and close_vals[j] > objetivo:
                salida_idx = j
                break
        exits.iloc[salida_idx] = True

    return entries, exits