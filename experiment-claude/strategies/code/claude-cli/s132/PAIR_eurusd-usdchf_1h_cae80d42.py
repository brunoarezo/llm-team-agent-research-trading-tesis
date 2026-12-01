import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.0, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _construir_zscore(df_a, df_b, ventana):
    """Spread sintético eurchf = log(eurusd) + log(usdchf), y su z-score
    calculado únicamente con información pasada y de la barra actual ya
    cerrada (rolling trailing, sin center, sin shift negativo)."""
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) + np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    desviacion_segura = desviacion.replace(0.0, np.nan)
    z = (spread - media) / desviacion_segura

    return idx, spread, media, desviacion, z


def indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, hold_max):
    idx, spread, media, desviacion, z = _construir_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["umbral_entrada_z"] = umbral_entrada_z
    out["umbral_salida_z"] = umbral_salida_z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, hold_max):
    idx, spread, media, desviacion, z = _construir_zscore(df_a, df_b, ventana)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()

    for i, fecha in enumerate(idx):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi <= -umbral_entrada_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi >= umbral_entrada_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            revertido = abs(zi) < umbral_salida_z
            tiempo_agotado = barras_en_posicion >= hold_max

            if revertido or tiempo_agotado:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto