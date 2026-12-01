import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_win": (20, 200, "int"),
    "vol_win": (10, 100, "int"),
    "k_in": (0.5, 3.0, "float"),
    "k_out": (0.1, 2.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ma_win, vol_win, k_in, k_out, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    ma = spread.rolling(window=ma_win, min_periods=ma_win).mean()
    resid = spread - ma

    vol = resid.rolling(window=vol_win, min_periods=vol_win).std()

    upper_out = -k_out * vol
    lower_in = -k_in * vol

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["ma"] = ma
    out["resid"] = resid
    out["vol"] = vol
    out["lower_in"] = lower_in
    out["upper_out"] = upper_out

    return out


def generate_signals(df_a, df_b, ma_win, vol_win, k_in, k_out, hold_max):
    ind = indicators(df_a, df_b, ma_win, vol_win, k_in, k_out, hold_max)

    resid = ind["resid"]
    lower_in = ind["lower_in"]
    upper_out = ind["upper_out"]

    valid = resid.notna() & lower_in.notna() & upper_out.notna()

    entradas_largo = (resid < lower_in) & valid
    entradas_corto = pd.Series(False, index=df_a.index)

    salidas_largo_signal = (resid > upper_out) & valid

    n = len(df_a)
    entradas_largo_arr = entradas_largo.to_numpy()
    salidas_largo_signal_arr = salidas_largo_signal.to_numpy()

    salidas_largo_final = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if salidas_largo_signal_arr[i] or bars_in_pos >= hold_max:
                salidas_largo_final[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entradas_largo_arr[i]:
                in_position = True
                bars_in_pos = 0

    salidas_largo = pd.Series(salidas_largo_final, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    entradas_largo = entradas_largo & ~salidas_largo
    entradas_corto = entradas_corto & ~salidas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto