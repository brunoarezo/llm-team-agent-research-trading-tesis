import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (2, 20, "int"),
    "vol_window": (50, 300, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def _compute_core(df_a, df_b, lookback, vol_window):
    # df_a = usdchf, df_b = eurusd
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(lookback))
    ret_b = np.log(close_b / close_b.shift(lookback))

    # las patas son inversas respecto al dolar: la suma cancela el factor
    # dolar y deja el componente eurchf implicito
    d = ret_a + ret_b

    mean_d = d.rolling(vol_window).mean()
    std_d = d.rolling(vol_window).std()
    z_d = (d - mean_d) / std_d

    # filtro de dislocacion real: la desviacion movil actual debe superar
    # su propia mediana movil de vol_window barras (todo con datos pasados)
    std_median = std_d.rolling(vol_window).median()

    return d, mean_d, std_d, z_d, std_median


def indicators(df_a, df_b, lookback, vol_window, entry_z, exit_z, hold_max):
    d, mean_d, std_d, z_d, std_median = _compute_core(df_a, df_b, lookback, vol_window)

    out = pd.DataFrame(index=df_a.index)
    out["ret_usdchf"] = np.log(df_a["close"] / df_a["close"].shift(lookback))
    out["ret_eurusd"] = np.log(df_b["close"] / df_b["close"].shift(lookback))
    out["d"] = d
    out["mean_d"] = mean_d
    out["std_d"] = std_d
    out["z_d"] = z_d
    out["std_median"] = std_median
    out["vol_filter"] = std_d > std_median
    return out


def generate_signals(df_a, df_b, lookback, vol_window, entry_z, exit_z, hold_max):
    d, mean_d, std_d, z_d, std_median = _compute_core(df_a, df_b, lookback, vol_window)

    vol_filter = (std_d > std_median).fillna(False)
    z = z_d.fillna(0.0)
    z_valid = z_d.notna()

    long_cond = (z_d < -entry_z).fillna(False) & vol_filter & z_valid
    short_cond = (z_d > entry_z).fillna(False) & vol_filter & z_valid

    n = len(df_a.index)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    long_arr = long_cond.to_numpy()
    short_arr = short_cond.to_numpy()
    z_arr = z.to_numpy()
    zvalid_arr = z_valid.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for t in range(n):
        if position == 0:
            if long_arr[t]:
                entradas_largo[t] = True
                position = 1
                entry_bar = t
            elif short_arr[t]:
                entradas_corto[t] = True
                position = -1
                entry_bar = t
        elif position == 1:
            bars_held = t - entry_bar
            converged = zvalid_arr[t] and (z_arr[t] >= -exit_z)
            timed_out = bars_held >= hold_max
            if converged or timed_out:
                salidas_largo[t] = True
                position = 0
                entry_bar = -1
        elif position == -1:
            bars_held = t - entry_bar
            converged = zvalid_arr[t] and (z_arr[t] <= exit_z)
            timed_out = bars_held >= hold_max
            if converged or timed_out:
                salidas_corto[t] = True
                position = 0
                entry_bar = -1

    entradas_largo = pd.Series(entradas_largo, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto