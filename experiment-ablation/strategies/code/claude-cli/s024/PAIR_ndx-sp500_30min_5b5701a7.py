import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (30, 150, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "m": (20, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop, m):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].loc[idx]
    close_b = df_b["close"].loc[idx]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    std = spread.rolling(window=ventana, min_periods=ventana).std()
    std_safe = std.replace(0.0, np.nan)
    z = (spread - media) / std_safe

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "std": std,
            "z": z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop, m):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, z_stop, m)
    z = ind["z"]
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    position = 0
    bars_in_pos = 0

    for i in range(len(idx)):
        zi = z_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
                if bars_in_pos >= m:
                    if position == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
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
            if abs(zi) < z_out or abs(zi) > z_stop or bars_in_pos >= m:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or abs(zi) > z_stop or bars_in_pos >= m:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto