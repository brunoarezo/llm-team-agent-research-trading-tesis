import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "ratio_asim": (1.05, 3.0, "float"),
    "max_bars": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, ratio_asim, max_bars):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    spread_mean = spread.rolling(ventana).mean()
    spread_std = spread.rolling(ventana).std()
    z = (spread - spread_mean) / spread_std

    rango_a = (df_a["high"] - df_a["low"]) / df_a["close"]
    rango_b = (df_b["high"] - df_b["low"]) / df_b["close"]

    rango_a_media = rango_a.rolling(ventana).mean()
    rango_b_media = rango_b.rolling(ventana).mean()

    expansion_a = rango_a / rango_a_media
    expansion_b = rango_b / rango_b_media

    asim_a_sobre_b = expansion_a / expansion_b
    asim_b_sobre_a = expansion_b / expansion_a

    sign_z = np.sign(z.fillna(0.0))
    cambio_signo = sign_z != sign_z.shift(1)
    grupo = cambio_signo.cumsum()
    streak = sign_z.groupby(grupo).cumcount() + 1

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["rango_a"] = rango_a
    out["rango_b"] = rango_b
    out["expansion_a"] = expansion_a
    out["expansion_b"] = expansion_b
    out["asim_a_sobre_b"] = asim_a_sobre_b
    out["asim_b_sobre_a"] = asim_b_sobre_a
    out["sign_z"] = sign_z
    out["streak"] = streak
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, ratio_asim, max_bars):
    ind = indicators(df_a, df_b, ventana, umbral_z, ratio_asim, max_bars)

    z = ind["z"]
    z_prev = z.shift(1)
    asim_a_sobre_b = ind["asim_a_sobre_b"]
    asim_b_sobre_a = ind["asim_b_sobre_a"]
    sign_z = ind["sign_z"]
    streak = ind["streak"]

    barato = (z < -umbral_z) & (asim_a_sobre_b > ratio_asim)
    caro = (z > umbral_z) & (asim_b_sobre_a > ratio_asim)

    entradas_largo = barato.fillna(False)
    entradas_corto = caro.fillna(False)

    cruce_arriba = (z_prev < 0) & (z >= 0)
    cruce_abajo = (z_prev > 0) & (z <= 0)

    tiempo_largo = (sign_z == -1) & (streak >= max_bars)
    tiempo_corto = (sign_z == 1) & (streak >= max_bars)

    stop_largo = z < -3 * umbral_z
    stop_corto = z > 3 * umbral_z

    salidas_largo = (cruce_arriba | tiempo_largo | stop_largo).fillna(False)
    salidas_corto = (cruce_abajo | tiempo_corto | stop_corto).fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto