import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
    "vol_max": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, vol_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    z = (spread - media) / desv.replace(0, np.nan)

    rango_a = (df_a["high"] - df_a["low"])
    rango_b = (df_b["high"] - df_b["low"])

    rango_medio_a = rango_a.rolling(20).mean()
    rango_medio_b = rango_b.rolling(20).mean()

    mediana_a = rango_a.rolling(500, min_periods=50).median()
    mediana_b = rango_b.rolling(500, min_periods=50).median()

    ratio_vol_a = rango_medio_a / mediana_a.replace(0, np.nan)
    ratio_vol_b = rango_medio_b / mediana_b.replace(0, np.nan)

    filtro_vol_ok = (ratio_vol_a <= vol_max) & (ratio_vol_b <= vol_max)

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["media"] = media
    df["desv"] = desv
    df["z"] = z
    df["ratio_vol_a"] = ratio_vol_a
    df["ratio_vol_b"] = ratio_vol_b
    df["filtro_vol_ok"] = filtro_vol_ok
    return df


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, hold_max, vol_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, vol_max)
    z = ind["z"]
    filtro_ok = ind["filtro_vol_ok"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    filtro_vals = filtro_ok.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        ok = filtro_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            if ok and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif ok and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto