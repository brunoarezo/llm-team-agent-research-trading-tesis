import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mecha_mult": (1.2, 4.0, "float"),
    "tendencia_n": (20, 120, "int"),
    "hold_max": (3, 20, "int"),
    "tercio_umbral": (0.5, 0.9, "float"),
}


def indicators(df, mecha_mult, tendencia_n, hold_max, tercio_umbral):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = (high - low).replace(0, np.nan)
    cuerpo = (close - open_).abs()
    mecha_inferior = np.minimum(open_, close) - low

    ratio_mecha = mecha_inferior / cuerpo.replace(0, np.nan)
    pos_cierre_rango = (close - low) / rango

    sma_tendencia = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    es_rechazo = (
        (ratio_mecha > mecha_mult)
        & (pos_cierre_rango > tercio_umbral)
    )

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["cuerpo"] = cuerpo
    out["mecha_inferior"] = mecha_inferior
    out["ratio_mecha"] = ratio_mecha
    out["pos_cierre_rango"] = pos_cierre_rango
    out["sma_tendencia"] = sma_tendencia
    out["es_rechazo"] = es_rechazo.astype(float)
    return out


def generate_signals(df, mecha_mult, tendencia_n, hold_max, tercio_umbral):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, mecha_mult, tendencia_n, hold_max, tercio_umbral)

    es_rechazo_prev = ind["es_rechazo"].shift(1).fillna(0).astype(bool)
    close_prev = close.shift(1)
    high_prev = high.shift(1)
    low_prev = low.shift(1)
    sma_prev = ind["sma_tendencia"].shift(1)

    confirmacion = (open_ < close_prev) & (close < close_prev)
    tendencia_alcista = close_prev > sma_prev

    entries = (es_rechazo_prev & confirmacion & tendencia_alcista).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    nivel_max_rechazo = np.nan
    nivel_min_rechazo = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    high_prev_arr = high_prev.to_numpy()
    low_prev_arr = low_prev.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salir = False
            if close_arr[i] > nivel_max_rechazo:
                salir = True
            elif close_arr[i] < nivel_min_rechazo:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True

            if salir:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
                nivel_max_rechazo = np.nan
                nivel_min_rechazo = np.nan

        if (not en_posicion) and entries_arr[i]:
            en_posicion = True
            barras_en_pos = 0
            nivel_max_rechazo = high_prev_arr[i]
            nivel_min_rechazo = low_prev_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits