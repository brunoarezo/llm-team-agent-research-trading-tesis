import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "max_hold": (4, 96, "int"),
    "vol_min": (0.0001, 0.01, "float"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold, vol_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    d = log_a - log_b
    media = d.rolling(ventana, min_periods=ventana).mean()
    desv = d.rolling(ventana, min_periods=ventana).std()

    media_prev = media.shift(1)
    desv_prev = desv.shift(1)

    z = (d - media_prev) / desv_prev

    out = pd.DataFrame(index=d.index)
    out["d"] = d
    out["media"] = media_prev
    out["desv"] = desv_prev
    out["z"] = z
    out["vol_ok"] = desv_prev > vol_min

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, max_hold, vol_min):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold, vol_min)
    z = ind["z"]
    vol_ok = ind["vol_ok"]

    valid = z.notna() & vol_ok

    entradas_largo_raw = valid & (z < -entry_z)
    entradas_corto_raw = valid & (z > entry_z)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    valid_vals = valid.values
    long_raw_vals = entradas_largo_raw.values
    short_raw_vals = entradas_corto_raw.values

    for i in range(n):
        zi = z_vals[i]
        has_z = valid_vals[i] and not np.isnan(zi)

        if position == 0:
            if long_raw_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif short_raw_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = False
            if has_z and abs(zi) < exit_z:
                should_exit = True
            if bars_in_pos >= max_hold:
                should_exit = True

            if should_exit:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto