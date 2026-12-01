import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 6.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desviacion

    vol_lookback = 4 * ventana
    vol_mediana = desviacion.rolling(window=vol_lookback, min_periods=vol_lookback).median()
    regimen_activo = (desviacion > vol_mediana).astype(float)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["vol_mediana"] = vol_mediana
    out["regimen_activo"] = regimen_activo
    out = out.reindex(df_a.index)
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)

    idx = df_a.index
    z_vals = ind["z"].to_numpy()
    regimen_vals = ind["regimen_activo"].to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for t in range(n):
        z_t = z_vals[t]
        reg_t = regimen_vals[t]

        if np.isnan(z_t) or np.isnan(reg_t):
            continue

        if estado == 0:
            if reg_t == 1.0 and z_t < -umbral_entrada:
                entradas_largo[t] = True
                estado = 1
                barras_en_posicion = 0
            elif reg_t == 1.0 and z_t > umbral_entrada:
                entradas_corto[t] = True
                estado = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            abs_z = abs(z_t)
            salir = (abs_z < umbral_salida) or (abs_z > umbral_stop) or (barras_en_posicion >= hold_max)

            if salir:
                if estado == 1:
                    salidas_largo[t] = True
                elif estado == -1:
                    salidas_corto[t] = True
                estado = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto