import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (10, 120, "int"),
    "vol_max": (1.0, 3.0, "float"),
    "vol_window": (60, 300, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, hold_max, vol_max, vol_window):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    # Retorno logaritmico acumulado sobre la ventana movil (solo datos pasados)
    cumret_a = ret_a.rolling(ventana).sum()
    cumret_b = ret_b.rolling(ventana).sum()

    d = cumret_a - cumret_b
    mean_d = d.rolling(ventana).mean()
    std_d = d.rolling(ventana).std()
    std_d_safe = std_d.replace(0.0, np.nan)
    z = (d - mean_d) / std_d_safe

    # Volatilidad realizada del diferencial de retornos (no acumulados)
    ret_diff = ret_a - ret_b
    vol_d = ret_diff.rolling(ventana).std()
    median_vol = vol_d.rolling(vol_window).median()
    median_vol_safe = median_vol.replace(0.0, np.nan)
    vol_ratio = vol_d / median_vol_safe

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["cumret_a"] = cumret_a
    out["cumret_b"] = cumret_b
    out["d"] = d
    out["mean_d"] = mean_d
    out["std_d"] = std_d
    out["z"] = z
    out["vol_d"] = vol_d
    out["median_vol"] = median_vol
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max, vol_max, vol_window):
    ind = indicators(df_a, df_b, ventana, umbral_z, hold_max, vol_max, vol_window)

    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    valid = z.notna() & vol_ratio.notna() & (vol_ratio <= vol_max)

    long_cond = (valid & (z < -umbral_z)).to_numpy()
    short_cond = (valid & (z > umbral_z)).to_numpy()
    z_vals = z.to_numpy()

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        z_ok = not math.isnan(zi)

        if position == 1:
            bars_in_pos += 1
            if (z_ok and zi >= 0.0) or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (z_ok and zi <= 0.0) or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if long_cond[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif short_cond[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto