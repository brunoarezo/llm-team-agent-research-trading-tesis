import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_media": (15, 250, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _calc_z(df_a, df_b, vent_media):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)
    media = log_spread.rolling(window=vent_media, min_periods=vent_media).mean()
    d = log_spread - media

    cambio_abs = log_spread.diff().abs()
    rango_realizado = cambio_abs.rolling(window=vent_media, min_periods=vent_media).mean()

    denom = rango_realizado * math.sqrt(vent_media)
    denom = denom.replace(0.0, np.nan)

    z_rango = d / denom

    return log_spread, media, rango_realizado, z_rango


def indicators(df_a, df_b, vent_media, z_entrada, z_salida, hold_max):
    log_spread, media, rango_realizado, z_rango = _calc_z(df_a, df_b, vent_media)

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["media_spread"] = media
    out["rango_realizado"] = rango_realizado
    out["d"] = log_spread - media
    out["z_rango"] = z_rango
    return out


def generate_signals(df_a, df_b, vent_media, z_entrada, z_salida, hold_max):
    _, _, _, z_rango = _calc_z(df_a, df_b, vent_media)

    n = len(z_rango)
    entradas_largo = pd.Series(False, index=z_rango.index)
    salidas_largo = pd.Series(False, index=z_rango.index)
    entradas_corto = pd.Series(False, index=z_rango.index)
    salidas_corto = pd.Series(False, index=z_rango.index)

    z_vals = z_rango.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            if posicion == 1:
                barras_en_pos += 1
            elif posicion == -1:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if z < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif z > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(z) < z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(z) < z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto