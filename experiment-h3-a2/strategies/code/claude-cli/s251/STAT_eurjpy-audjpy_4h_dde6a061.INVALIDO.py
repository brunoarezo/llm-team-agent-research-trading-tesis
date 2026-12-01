import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "vol_ventana": (10, 60, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, vol_ventana, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    m = s.rolling(window=ventana, min_periods=ventana).mean()

    diffs = s.diff()
    vol_diff = diffs.rolling(window=vol_ventana, min_periods=vol_ventana).std()
    v = vol_diff * np.sqrt(float(ventana))

    z = (s - m) / v

    z_lag = z.shift(1)
    v_lag = v.shift(1)
    v_median_250 = v_lag.rolling(window=250, min_periods=50).median()

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["m"] = m
    out["v"] = v
    out["z"] = z
    out["z_lag"] = z_lag
    out["v_lag"] = v_lag
    out["v_median_250"] = v_median_250
    return out


def generate_signals(df_a, df_b, ventana, vol_ventana, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, ventana, vol_ventana, z_entry, z_exit, hold_max)

    z_lag = ind["z_lag"]
    v_lag = ind["v_lag"]
    v_median = ind["v_median_250"]

    valid = z_lag.notna() & v_lag.notna() & v_median.notna()
    vol_ok = v_lag > v_median

    barato = valid & vol_ok & (z_lag <= -z_entry)
    caro = valid & vol_ok & (z_lag >= z_entry)
    exit_cond = valid & (z_lag.abs() <= z_exit)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    barato_v = barato.values
    caro_v = caro.values
    exit_v = exit_cond.values

    position = 0
    bars_in_pos = 0

    el = entradas_largo.values
    sl = salidas_largo.values
    ec = entradas_corto.values
    sc = salidas_corto.values

    for i in range(n):
        if position == 0:
            if barato_v[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif caro_v[i]:
                ec[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if exit_v[i] or bars_in_pos >= hold_max:
                    sl[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if exit_v[i] or bars_in_pos >= hold_max:
                    sc[i] = True
                    position = 0
                    bars_in_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto