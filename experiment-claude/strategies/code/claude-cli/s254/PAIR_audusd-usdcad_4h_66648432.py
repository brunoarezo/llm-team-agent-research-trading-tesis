import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _zscore(df_a, df_b, ventana):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    return spread, media, desv, z, common_idx


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    spread, media, desv, z, common_idx = _zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=common_idx)
    out["log_a"] = np.log(df_a.loc[common_idx, "close"])
    out["log_b"] = np.log(df_b.loc[common_idx, "close"])
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    spread, media, desv, z, common_idx = _zscore(df_a, df_b, ventana)

    n = len(common_idx)
    entradas_largo = pd.Series(False, index=common_idx)
    salidas_largo = pd.Series(False, index=common_idx)
    entradas_corto = pd.Series(False, index=common_idx)
    salidas_corto = pd.Series(False, index=common_idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0
    armado = True  # controla la no-reentrada: hay que volver a cruzar el umbral desde dentro de la banda

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if armado and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
                armado = False
            elif armado and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
                armado = False
            else:
                if -z_entrada <= zi <= z_entrada:
                    armado = True
        else:
            barras_en_posicion += 1
            salir_por_reversion = abs(zi) < z_salida
            salir_por_tiempo = barras_en_posicion >= hold_max

            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
                armado = False
            else:
                if -z_entrada <= zi <= z_entrada:
                    armado = True

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto