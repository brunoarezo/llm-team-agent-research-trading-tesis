import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (5, 30, "int"),
    "vent_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r_a = log_a - log_a.shift(ventana)
    r_c = -(log_b - log_b.shift(ventana))
    spread = r_a - r_c
    return spread


def indicators(df_a, df_b, ventana, vent_z, z_in, z_out, hold_max):
    spread = _spread(df_a, df_b, ventana)
    media = spread.rolling(vent_z).mean()
    desv = spread.rolling(vent_z).std()
    z = (spread - media) / desv

    desv_pct = desv.rolling(500, min_periods=50).rank(pct=True)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = np.log(df_a["close"]) - np.log(df_a["close"]).shift(ventana)
    out["r_c"] = -(np.log(df_b["close"]) - np.log(df_b["close"]).shift(ventana))
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_percentil"] = desv_pct
    return out


def generate_signals(df_a, df_b, ventana, vent_z, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ventana, vent_z, z_in, z_out, hold_max)
    z = ind["z"]
    vol_ok = ind["desv_percentil"] >= 0.5

    valid = z.notna() & vol_ok

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            if posicion != 0:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if posicion == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            continue

        zi = z_vals[i]

        if posicion == 0:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -z_out or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= z_out or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto