import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (40, 300, "int"),
    "z_entrada": (1.5, 4.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desvio.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    cruce_abajo = (z_prev >= -z_entrada) & (z < -z_entrada)
    cruce_arriba = (z_prev <= z_entrada) & (z > z_entrada)

    valido = z.notna() & z_prev.notna()
    cruce_abajo = cruce_abajo & valido
    cruce_arriba = cruce_arriba & valido

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    idx_list = idx

    for i in range(len(idx_list)):
        zi = z_vals[i]
        zi_valido = not np.isnan(zi)

        if posicion == 1:
            barras_en_pos += 1
            if (zi_valido and abs(zi) < z_salida) or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if (zi_valido and abs(zi) < z_salida) or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if cruce_abajo.iloc[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cruce_arriba.iloc[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto