import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_largo": (60, 220, "int"),
    "ma_corto": (10, 40, "int"),
    "n_ref": (10, 40, "int"),
    "k_atr": (0.3, 2.5, "float"),
    "hold_max": (10, 60, "int"),
}

# Constantes fijas de implementación (no son parámetros libres optimizables)
_PENDIENTE_N = 10  # barras hacia atrás para medir la pendiente de la SMA larga
_ATR_N = 14        # ventana estándar del ATR


def indicators(df, ma_largo, ma_corto, n_ref, k_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_largo = close.rolling(ma_largo).mean()
    sma_corto = close.rolling(ma_corto).mean()

    # Pendiente de la media larga: diferencia frente a su valor hace _PENDIENTE_N barras
    pendiente_largo = sma_largo - sma_largo.shift(_PENDIENTE_N)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_N).mean()

    # Máximo de las n_ref barras PREVIAS a la actual (shift(1) evita mirar la barra en curso)
    max_ref = high.rolling(n_ref).max().shift(1)

    # Profundidad del retroceso actual respecto a ese máximo reciente
    retroceso = max_ref - close

    # Marca si en la barra previa el cierre estaba por encima de la media corta previa
    was_above_short = (prev_close > sma_corto.shift(1)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["pendiente_largo"] = pendiente_largo
    out["atr"] = atr
    out["max_ref"] = max_ref
    out["retroceso"] = retroceso
    out["was_above_short"] = was_above_short
    return out


def generate_signals(df, ma_largo, ma_corto, n_ref, k_atr, hold_max):
    ind = indicators(df, ma_largo, ma_corto, n_ref, k_atr, hold_max)
    close = df["close"]

    # Régimen alcista: cierre por encima de la SMA larga y con pendiente positiva
    regimen_alcista = (close > ind["sma_largo"]) & (ind["pendiente_largo"] > 0)

    # Retroceso hacia/por debajo de la media corta, habiendo estado por encima antes
    retroceso_media = (close <= ind["sma_corto"]) & (ind["was_above_short"] > 0.5)

    # El retroceso desde el máximo reciente debe ser al menos k_atr veces el ATR
    retroceso_suficiente = ind["retroceso"] >= (k_atr * ind["atr"])

    entrada_bruta = (regimen_alcista & retroceso_media & retroceso_suficiente).fillna(False)

    # Condiciones de salida evaluadas barra a barra
    ruptura_tendencia = (close < ind["sma_largo"]).fillna(False)
    recuperacion_max = (close > ind["max_ref"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entrada_arr = entrada_bruta.to_numpy()
    ruptura_arr = ruptura_tendencia.to_numpy()
    recuperacion_arr = recuperacion_max.to_numpy()

    en_posicion = False
    barras_en_pos = 0

    for i in range(n):
        if not en_posicion:
            if entrada_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if recuperacion_arr[i] or ruptura_arr[i] or barras_en_pos >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits