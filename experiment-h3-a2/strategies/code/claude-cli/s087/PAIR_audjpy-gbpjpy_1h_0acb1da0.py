import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (5, 60, "int"),
    "n_ancla": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, n_vol, n_ancla, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a) - np.log(close_a.shift(1))
    r_b = np.log(close_b) - np.log(close_b.shift(1))

    vol_a = r_a.rolling(n_vol).std()
    vol_b = r_b.rolling(n_vol).std()

    rn_a = r_a / vol_a
    rn_b = r_b / vol_b

    s_a = rn_a.rolling(n_ancla).sum()
    s_b = rn_b.rolling(n_ancla).sum()

    spread = s_a - s_b
    media_spread = spread.rolling(n_ancla).mean()
    desv_spread = spread.rolling(n_ancla).std()
    z = (spread - media_spread) / desv_spread

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["s_a"] = s_a
    out["s_b"] = s_b
    out["spread"] = spread
    out["media_spread"] = media_spread
    out["desv_spread"] = desv_spread
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_vol, n_ancla, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, n_vol, n_ancla, z_entrada, z_salida, hold_max)
    z = ind["z"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -z_entrada:
                posicion = 1
                barras_en_pos = 0
                entradas_largo.iloc[i] = True
            elif zi > z_entrada:
                posicion = -1
                barras_en_pos = 0
                entradas_corto.iloc[i] = True

        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto