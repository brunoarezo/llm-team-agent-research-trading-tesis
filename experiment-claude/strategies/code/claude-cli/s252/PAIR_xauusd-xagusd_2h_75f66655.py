import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max):
    close_au = df_a["close"]
    close_ag = df_b["close"]

    r_au = np.log(close_au / close_au.shift(1))
    r_ag = np.log(close_ag / close_ag.shift(1))

    sd_au = r_au.rolling(lookback).std()
    sd_ag = r_ag.rolling(lookback).std()

    d = (r_au / sd_au) - (r_ag / sd_ag)

    mean_d = d.rolling(lookback).mean()
    std_d = d.rolling(lookback).std()

    z = (d - mean_d) / std_d

    out = pd.DataFrame(index=df_a.index)
    out["r_au"] = r_au
    out["r_ag"] = r_ag
    out["sd_au"] = sd_au
    out["sd_ag"] = sd_ag
    out["d"] = d
    out["mean_d"] = mean_d
    out["std_d"] = std_d
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max)
    z_vals = ind["z"].values
    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread (A largo / B corto), -1 = corto spread
    bars_in_trade = 0
    prev_z = np.nan

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            prev_z = zi
            continue

        if position == 0:
            if not np.isnan(prev_z):
                if zi < -z_entry and not (prev_z < -z_entry):
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_trade = 0
                elif zi > z_entry and not (prev_z > z_entry):
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_trade = 0
        else:
            bars_in_trade += 1
            exit_now = (abs(zi) < z_exit) or (abs(zi) > z_stop) or (bars_in_trade >= hold_max)
            if exit_now:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_trade = 0

        prev_z = zi

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto