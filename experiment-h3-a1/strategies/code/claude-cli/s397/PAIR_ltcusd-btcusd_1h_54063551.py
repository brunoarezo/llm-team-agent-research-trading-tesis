import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _zscore(df_a, df_b, ventana):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desvio

    return spread, media, desvio, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    spread, media, desvio, z = _zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desvio_spread"] = desvio
    out["zscore"] = z
    out["umbral_z"] = umbral_z
    out["umbral_salida"] = umbral_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    _, _, _, z = _zscore(df_a, df_b, ventana)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    pos = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zt = z_vals[i]

        if np.isnan(zt):
            continue

        z_prev = z_vals[i - 1] if i > 0 else np.nan
        prev_valido = not np.isnan(z_prev)

        if pos == 0:
            # Condicion de entrada en largo: cruce hacia abajo del umbral negativo
            cruce_largo = zt < -umbral_z and (not prev_valido or z_prev >= -umbral_z)
            cruce_corto = zt > umbral_z and (not prev_valido or z_prev <= umbral_z)

            if cruce_largo:
                entradas_largo.iloc[i] = True
                pos = 1
                barras_en_pos = 0
            elif cruce_corto:
                entradas_corto.iloc[i] = True
                pos = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversion = abs(zt) < umbral_salida
            salir_por_tiempo = barras_en_pos >= hold_max

            if pos == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo.iloc[i] = True
                pos = 0
                barras_en_pos = 0
            elif pos == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto.iloc[i] = True
                pos = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto