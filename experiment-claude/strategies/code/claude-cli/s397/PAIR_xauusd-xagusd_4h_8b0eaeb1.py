import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 300, "int"),
    "umbral_z": (1.0, 3.5, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "vol_max": (1.0, 4.0, "float"),
}


def _spread_y_z(df_a, df_b, ventana):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    idx = close_a.index.intersection(close_b.index)
    idx = idx.sort_values()

    s = (np.log(close_a.loc[idx]) - np.log(close_b.loc[idx])).copy()
    s.name = "spread"

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    sigma = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (s - media) / sigma.replace(0.0, np.nan)

    return idx, s, media, sigma, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_max):
    ventana = int(ventana)

    idx, s, media, sigma, z = _spread_y_z(df_a, df_b, ventana)

    # Volatilidad realizada del residuo en ventana corta (mitad de la ventana principal)
    ventana_corta = max(5, ventana // 2)
    vol_corta = s.diff().rolling(window=ventana_corta, min_periods=ventana_corta).std(ddof=0)
    vol_mediana = vol_corta.rolling(window=ventana, min_periods=ventana).median()

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["vol_corta"] = vol_corta
    out["vol_mediana"] = vol_mediana
    out["vol_ratio"] = vol_corta / vol_mediana.replace(0.0, np.nan)

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_max):
    ventana = int(ventana)
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_max)
    idx = ind.index

    z = ind["z"]
    z_prev = z.shift(1)
    vol_ratio = ind["vol_ratio"]

    valido = z.notna() & z_prev.notna() & vol_ratio.notna()
    regimen_ok = (vol_ratio <= vol_max) & valido

    cruce_abajo = (z < -umbral_z) & (z_prev >= -umbral_z) & valido
    cruce_arriba = (z > umbral_z) & (z_prev <= umbral_z) & valido

    entradas_largo_raw = (cruce_abajo & regimen_ok).to_numpy(copy=True)
    entradas_corto_raw = (cruce_arriba & regimen_ok).to_numpy(copy=True)

    z_abs = z.abs().to_numpy(copy=True)
    z_valid = z.notna().to_numpy(copy=True)

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if posicion == 0:
            if entradas_largo_raw[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif entradas_corto_raw[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_reversion = z_valid[i] and (z_abs[i] < umbral_salida)
            salir_por_tiempo = barras_en_posicion >= hold_max

            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto