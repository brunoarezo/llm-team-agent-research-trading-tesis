import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (3, 60, "int"),
}


def _log_spread(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]

    base_a = close_a.rolling(ventana).apply(lambda x: x[0], raw=True)
    base_b = close_b.rolling(ventana).apply(lambda x: x[0], raw=True)

    norm_a = np.log(close_a / base_a)
    norm_b = np.log(close_b / base_b)

    spread = norm_a - norm_b
    return spread


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max):
    spread = _log_spread(df_a, df_b, ventana)

    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()

    zscore = (spread - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, hold_max)
    z = ind["zscore"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 0:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_out or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_out or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto