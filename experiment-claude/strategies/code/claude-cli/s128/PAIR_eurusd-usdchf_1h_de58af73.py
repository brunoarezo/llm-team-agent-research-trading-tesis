import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "vol_lookback": (50, 400, "int"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, vol_lookback, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # s = log(eurusd) + log(usdchf) ~ -log(eurchf)
    s = log_a + log_b

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    sigma = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / sigma

    # Umbral de volatilidad mínima: la desviación típica actual debe superar
    # su mediana histórica (calculada solo con datos pasados, expanding)
    sigma_mediana_hist = sigma.rolling(window=vol_lookback, min_periods=vol_lookback).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["sigma_mediana_hist"] = sigma_mediana_hist
    out["vol_suficiente"] = sigma > sigma_mediana_hist

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, vol_lookback, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, vol_lookback, hold_max)

    z = ind["z"]
    vol_ok = ind["vol_suficiente"].fillna(False)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valores = z.to_numpy()
    vol_ok_valores = vol_ok.to_numpy()

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_valores[i]

        if np.isnan(zi):
            # Sin dato válido: no se puede decidir nada en esta barra.
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if vol_ok_valores[i]:
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= 0 or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= 0 or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto