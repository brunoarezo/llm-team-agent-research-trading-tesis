import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_liq": (48, 400, "int"),
    "ratio_tics": (0.4, 0.9, "float"),
    "ventana_caida": (3, 16, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "hold_max": (8, 60, "int"),
}


def indicators(df, ventana_liq, ratio_tics, ventana_caida, k_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Mediana movil larga del volumen de tics (hasta t-1, sin incluir t)
    mv = volume.rolling(ventana_liq, min_periods=ventana_liq).median().shift(1)
    v_prev = volume.shift(1)
    ratio_vol = v_prev / mv

    # ATR(24) clasico, calculado solo con datos hasta la barra actual
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr24 = tr.rolling(24, min_periods=24).mean()
    atr_prev = atr24.shift(1)

    close_prev = close.shift(1)
    close_ref = close.shift(1 + ventana_caida)
    caida = close_prev - close_ref
    caida_umbral = -k_atr * atr_prev

    out = pd.DataFrame(index=df.index)
    out["ratio_vol"] = ratio_vol
    out["atr_prev"] = atr_prev
    out["close_prev"] = close_prev
    out["close_ref"] = close_ref
    out["caida"] = caida
    out["caida_umbral"] = caida_umbral
    return out


def generate_signals(df, ventana_liq, ratio_tics, ventana_caida, k_atr, hold_max):
    ind = indicators(df, ventana_liq, ratio_tics, ventana_caida, k_atr, hold_max)
    close = df["close"]

    libro_delgado = ind["ratio_vol"] < ratio_tics
    caida_relevante = ind["caida"] < ind["caida_umbral"]

    entries_raw = (libro_delgado & caida_relevante).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    bars_in_pos = 0
    nivel_objetivo = np.nan
    ratio_repuesto_count = 0

    ratio_vol_arr = ind["ratio_vol"].values
    close_ref_arr = ind["close_ref"].values
    close_arr = close.values
    entries_raw_arr = entries_raw.values

    for i in range(n):
        if not in_pos:
            if entries_raw_arr[i]:
                entries.iloc[i] = True
                in_pos = True
                bars_in_pos = 0
                nivel_objetivo = close_ref_arr[i]
                ratio_repuesto_count = 0
        else:
            bars_in_pos += 1

            # Condicion: libro repuesto (ratio > 1.0) durante dos barras consecutivas
            rv = ratio_vol_arr[i]
            if not np.isnan(rv) and rv > 1.0:
                ratio_repuesto_count += 1
            else:
                ratio_repuesto_count = 0

            recuperado = (not np.isnan(nivel_objetivo)) and (close_arr[i] > nivel_objetivo)
            repuesto_libro = ratio_repuesto_count >= 2
            tiempo_agotado = bars_in_pos >= hold_max

            if recuperado or repuesto_libro or tiempo_agotado:
                exits.iloc[i] = True
                in_pos = False
                bars_in_pos = 0
                nivel_objetivo = np.nan
                ratio_repuesto_count = 0

    return entries, exits