import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "max_barras": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = close_a / close_a.shift(ventana) - 1.0
    ret_b = close_b / close_b.shift(ventana) - 1.0

    mean_a = ret_a.rolling(ventana).mean()
    std_a = ret_a.rolling(ventana).std()
    mean_b = ret_b.rolling(ventana).mean()
    std_b = ret_b.rolling(ventana).std()

    z_a = (ret_a - mean_a) / std_a.replace(0.0, np.nan)
    z_b = (ret_b - mean_b) / std_b.replace(0.0, np.nan)

    spread = z_a - z_b
    spread_mean = spread.rolling(ventana).mean()
    spread_std = spread.rolling(ventana).std()
    z_spread = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z_spread"] = z_spread
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, max_barras)
    z = ind["z_spread"]

    index = df_a.index
    n = len(index)

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= 0.0 or barras_en_posicion >= max_barras:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= 0.0 or barras_en_posicion >= max_barras:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto