import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lb": (10, 80, "int"),
    "z_len": (20, 150, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, lb, z_len, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = close_a.pct_change(lb)
    r_b = close_b.pct_change(lb)

    s = r_a - r_b
    media = s.rolling(z_len).mean()
    desv = s.rolling(z_len).std()
    z = (s - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lb, z_len, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, lb, z_len, z_in, z_out, hold_max)
    z = ind["z"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    pos = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if pos == 0:
            if not np.isnan(zi):
                if zi < -z_in:
                    pos = 1
                    bars_in_pos = 0
                    entradas_largo.iloc[i] = True
                elif zi > z_in:
                    pos = -1
                    bars_in_pos = 0
                    entradas_corto.iloc[i] = True
        else:
            bars_in_pos += 1
            salir = False
            if not np.isnan(zi) and abs(zi) < z_out:
                salir = True
            if bars_in_pos >= hold_max:
                salir = True

            if salir:
                if pos == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                pos = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto