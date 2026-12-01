import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "vol_n": (10, 100, "int"),
    "act_min": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, vol_n, act_min, hold_max):
    # r = log(eurusd) + log(usdchf) = log(eur/chf) -> proxy del spread eur-chf
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a + log_b

    r_mean = r.rolling(window=ventana, min_periods=ventana).mean()
    r_std = r.rolling(window=ventana, min_periods=ventana).std()
    r_std_safe = r_std.replace(0.0, np.nan)
    z = (r - r_mean) / r_std_safe

    vol_a_mean = df_a["volume"].rolling(window=vol_n, min_periods=vol_n).mean()
    vol_b_mean = df_b["volume"].rolling(window=vol_n, min_periods=vol_n).mean()
    vol_ratio_a = df_a["volume"] / vol_a_mean.replace(0.0, np.nan)
    vol_ratio_b = df_b["volume"] / vol_b_mean.replace(0.0, np.nan)

    # actividad relativa: la pata que más se ha desplazado respecto a su propia media
    act_ratio = pd.concat([vol_ratio_a, vol_ratio_b], axis=1).max(axis=1)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["r_mean"] = r_mean
    out["r_std"] = r_std
    out["z"] = z
    out["vol_ratio_a"] = vol_ratio_a
    out["vol_ratio_b"] = vol_ratio_b
    out["act_ratio"] = act_ratio
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, vol_n, act_min, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, vol_n, act_min, hold_max)
    z = ind["z"]
    act = ind["act_ratio"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    act_vals = act.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ai = act_vals[i]
        if np.isnan(zi) or np.isnan(ai):
            continue

        if position == 0:
            if zi < -umbral_z and ai > act_min:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > umbral_z and ai > act_min:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if zi >= 0.0 or bars_in_pos >= hold_max:
                    salidas_largo.iat[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if zi <= 0.0 or bars_in_pos >= hold_max:
                    salidas_corto.iat[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto