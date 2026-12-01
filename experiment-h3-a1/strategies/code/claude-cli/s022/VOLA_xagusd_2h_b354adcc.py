import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "q_bajo": (0.4, 0.9, "float"),
    "q_alto": (1.1, 2.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_vol, q_bajo, q_alto, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    vol_mediana = volume.rolling(n_vol, min_periods=n_vol).median()
    tr_mediana = tr.rolling(n_vol, min_periods=n_vol).median()

    vol_ratio = volume / vol_mediana
    tr_ratio = tr / tr_mediana

    umbral_bajo = vol_mediana * q_bajo
    umbral_alto = vol_mediana * q_alto

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["vol_mediana"] = vol_mediana
    out["tr_mediana"] = tr_mediana
    out["vol_ratio"] = vol_ratio
    out["tr_ratio"] = tr_ratio
    out["umbral_bajo"] = umbral_bajo
    out["umbral_alto"] = umbral_alto
    return out


def generate_signals(df, n_vol, q_bajo, q_alto, hold_max):
    ind = indicators(df, n_vol, q_bajo, q_alto, hold_max)

    volumen_valido = df["volume"] > 0
    datos_listos = ind["vol_mediana"].notna() & ind["tr_mediana"].notna()

    regimen_tranquilo = (
        (ind["vol_ratio"] < q_bajo)
        & (ind["tr_ratio"] < 1.0)
        & datos_listos
        & volumen_valido
    )

    normalizacion = (ind["vol_ratio"] > q_alto) & datos_listos

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    regimen_arr = regimen_tranquilo.to_numpy()
    normalizacion_arr = normalizacion.to_numpy()

    for i in range(n):
        if not en_posicion:
            if regimen_arr[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if normalizacion_arr[i] or barras_en_posicion >= hold_max:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entradas, salidas