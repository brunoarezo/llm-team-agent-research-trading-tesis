import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "max_barras": (12, 96, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop, max_barras):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desviacion

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop, max_barras):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, z_stop, max_barras)
    z = ind["z"]
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(len(idx)):
        zi = z.iloc[i]
        if pd.isna(zi):
            continue
        ts = idx[i]

        if position == 0:
            if zi < -z_in:
                entradas_largo.loc[ts] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                entradas_corto.loc[ts] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salir = (abs(zi) < z_out) or (abs(zi) > z_stop) or (bars_in_pos >= max_barras)
            if position == 1 and salir:
                salidas_largo.loc[ts] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and salir:
                salidas_corto.loc[ts] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto