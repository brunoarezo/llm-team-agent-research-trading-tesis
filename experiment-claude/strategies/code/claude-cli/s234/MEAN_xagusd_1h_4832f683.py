import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "k_entrada": (1.0, 3.5, "float"),
    "k_salida": (0.0, 2.0, "float"),
    "hold_max": (3, 60, "int"),
}


def indicators(df, n, k_entrada, k_salida, hold_max):
    media = df["close"].rolling(n).mean()
    sigma = df["close"].rolling(n).std()

    dist_sigma = (df["close"] - media) / sigma.replace(0, np.nan)
    umbral_entrada = media - k_entrada * sigma
    umbral_salida = media - k_salida * sigma
    retorno = df["close"].pct_change()

    return pd.DataFrame({
        "media": media,
        "sigma": sigma,
        "dist_sigma": dist_sigma,
        "umbral_entrada": umbral_entrada,
        "umbral_salida": umbral_salida,
        "retorno": retorno,
    })


def generate_signals(df, n, k_entrada, k_salida, hold_max):
    ind = indicators(df, n, k_entrada, k_salida, hold_max)

    cond_entrada_base = (df["close"] <= ind["umbral_entrada"]) & (ind["retorno"] < 0)
    cond_salida_base = df["close"] >= ind["umbral_salida"]

    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    cond_entrada_valida = cond_entrada_base.fillna(False).to_numpy()
    cond_salida_valida = cond_salida_base.fillna(False).to_numpy()

    for i in range(len(df)):
        if not en_posicion:
            if cond_entrada_valida[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if cond_salida_valida[i] or barras_en_posicion >= hold_max:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entradas, salidas