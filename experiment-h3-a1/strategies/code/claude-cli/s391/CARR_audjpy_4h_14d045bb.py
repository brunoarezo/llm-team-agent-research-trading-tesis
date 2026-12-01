import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_tendencia": (60, 300, "int"),
    "ventana_retro": (5, 40, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ventana_tendencia, ventana_retro, k_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(ventana_tendencia).mean()
    shift_periodo = max(1, ventana_tendencia // 4)
    sma_tendencia_prev = sma_tendencia.shift(shift_periodo)
    pendiente = sma_tendencia - sma_tendencia_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    max_reciente = high.rolling(ventana_retro).max()
    retroceso = max_reciente - close
    retroceso_en_atr = retroceso / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["pendiente"] = pendiente
    out["atr"] = atr
    out["max_reciente"] = max_reciente
    out["retroceso"] = retroceso
    out["retroceso_en_atr"] = retroceso_en_atr
    return out


def generate_signals(df, ventana_tendencia, ventana_retro, k_atr, hold_max):
    close = df["close"]
    ind = indicators(df, ventana_tendencia, ventana_retro, k_atr, hold_max)

    sma_tendencia = ind["sma_tendencia"]
    pendiente = ind["pendiente"]
    atr = ind["atr"]
    max_reciente = ind["max_reciente"]
    retroceso = ind["retroceso"]

    tendencia_alcista = (close > sma_tendencia) & (pendiente > 0)
    condicion_retroceso = retroceso >= (k_atr * atr)

    valido = tendencia_alcista & condicion_retroceso & atr.notna() & sma_tendencia.notna() & max_reciente.notna()

    entries = valido.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    sma_vals = sma_tendencia.values
    entries_vals = entries.values

    en_posicion = False
    barras_en_posicion = 0
    nivel_recuperacion = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida = False
            if not np.isnan(nivel_recuperacion) and close_vals[i] >= nivel_recuperacion:
                salida = True
            if not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]:
                salida = True
            if barras_en_posicion >= hold_max:
                salida = True
            if salida:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                nivel_recuperacion = np.nan
                continue

        if (not en_posicion) and entries_vals[i]:
            en_posicion = True
            barras_en_posicion = 0
            nivel_recuperacion = max_reciente.iloc[i]

    return entries, exits