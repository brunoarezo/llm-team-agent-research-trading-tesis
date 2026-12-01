import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (12, 240, "int"),
    "vol_floor": (0.3, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max, vol_floor):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / desv

    vol_z = z.rolling(window=ventana, min_periods=ventana).std()
    mediana_vol_z = vol_z.rolling(window=1000, min_periods=ventana).median()

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = s
    df["media"] = media
    df["desv"] = desv
    df["z"] = z
    df["vol_z"] = vol_z
    df["mediana_vol_z"] = mediana_vol_z
    df["vol_activa"] = vol_z > (vol_floor * mediana_vol_z)

    return df


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max, vol_floor):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, hold_max, vol_floor)
    z = ind["z"]
    vol_activa = ind["vol_activa"].fillna(False)
    n = len(df_a)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_valores = z.to_numpy()
    vol_valores = vol_activa.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_np = np.zeros(n, dtype=bool)
    salidas_largo_np = np.zeros(n, dtype=bool)
    entradas_corto_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_valores[i]
        vol_i = vol_valores[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_largo_np[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_corto_np[i] = True
                posicion = 0
                barras_en_pos = 0
        else:
            if vol_i:
                if zi < -z_in:
                    entradas_largo_np[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_in:
                    entradas_corto_np[i] = True
                    posicion = -1
                    barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_np, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_np, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_np, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_np, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto