import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_mom": (10, 80, "int"),
    "ventana_z": (40, 250, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.05, 1.0, "float"),
    "max_barras": (20, 150, "int"),
}


def indicators(df_a, df_b, ventana_mom, ventana_z, umbral_entrada, umbral_salida, max_barras):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].loc[idx]
    close_b = df_b["close"].loc[idx]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a - log_a.shift(ventana_mom)
    ret_b = log_b - log_b.shift(ventana_mom)

    spread = ret_a - ret_b

    media = spread.rolling(ventana_z).mean()
    sd = spread.rolling(ventana_z).std()
    z = (spread - media) / sd

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "spread": spread,
            "media_spread": media,
            "sd_spread": sd,
            "z": z,
            "umbral_entrada_sup": pd.Series(umbral_entrada, index=idx),
            "umbral_entrada_inf": pd.Series(-umbral_entrada, index=idx),
            "umbral_salida": pd.Series(umbral_salida, index=idx),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana_mom, ventana_z, umbral_entrada, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana_mom, ventana_z, umbral_entrada, umbral_salida, max_barras)
    idx = ind.index
    z = ind["z"].to_numpy()
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0
    bars_in_trade = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi <= -umbral_entrada:
                entradas_largo[i] = True
                position = 1
                bars_in_trade = 0
            elif zi >= umbral_entrada:
                entradas_corto[i] = True
                position = -1
                bars_in_trade = 0

        elif position == 1:
            bars_in_trade += 1
            if abs(zi) <= umbral_salida or bars_in_trade >= max_barras:
                salidas_largo[i] = True
                position = 0
                bars_in_trade = 0

        elif position == -1:
            bars_in_trade += 1
            if abs(zi) <= umbral_salida or bars_in_trade >= max_barras:
                salidas_corto[i] = True
                position = 0
                bars_in_trade = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto