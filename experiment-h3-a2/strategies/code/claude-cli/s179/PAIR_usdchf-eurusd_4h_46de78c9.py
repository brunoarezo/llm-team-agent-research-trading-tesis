import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.5, 3.5, "float"),
    "exit_z": (0.2, 1.5, "float"),
    "asym_mult": (1.2, 3.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, asym_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # usdchf invertido respecto a eurusd: spread = log(usdchf) + log(eurusd)
    spread = log_a + log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desvio = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - media) / desvio

    # Asimetría de rango: rango medio de las últimas 3 barras de cada pata
    rango_a = (df_a["high"] - df_a["low"])
    rango_b = (df_b["high"] - df_b["low"])

    rango_a_mean3 = rango_a.rolling(3, min_periods=3).mean()
    rango_b_mean3 = rango_b.rolling(3, min_periods=3).mean()

    # Evitar división por cero
    ratio_a_sobre_b = rango_a_mean3 / rango_b_mean3.replace(0, np.nan)
    ratio_b_sobre_a = rango_b_mean3 / rango_a_mean3.replace(0, np.nan)

    asimetria_a_domina = ratio_a_sobre_b > asym_mult
    asimetria_b_domina = ratio_b_sobre_a > asym_mult
    asimetria_ok = (asimetria_a_domina | asimetria_b_domina)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["rango_a_mean3"] = rango_a_mean3
    out["rango_b_mean3"] = rango_b_mean3
    out["ratio_a_sobre_b"] = ratio_a_sobre_b
    out["ratio_b_sobre_a"] = ratio_b_sobre_a
    out["asimetria_ok"] = asimetria_ok

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, asym_mult, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, asym_mult, hold_max)
    z = ind["z"]
    asimetria_ok = ind["asimetria_ok"].fillna(False)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    asim_vals = asimetria_ok.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        asim_i = asim_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -entry_z and asim_i:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > entry_z and asim_i:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < exit_z or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < exit_z or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto