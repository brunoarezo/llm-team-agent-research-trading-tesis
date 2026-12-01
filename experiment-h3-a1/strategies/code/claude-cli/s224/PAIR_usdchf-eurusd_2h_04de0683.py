import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, vol_mult, hold_max):
    # df_a = usdchf, df_b = eurusd
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # spread = log-cociente entre usdchf y eurusd (residuo ~ euro-franco)
    spread = log_a - log_b

    spread_mean = spread.rolling(z_win).mean()
    spread_std = spread.rolling(z_win).std()

    zscore = (spread - spread_mean) / spread_std

    short_win = max(2, z_win // 4)
    short_std = spread.rolling(short_win).std()

    vol_ratio = short_std / spread_std

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["short_std"] = short_std
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, vol_mult, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, vol_mult, hold_max)
    zscore = ind["zscore"]
    vol_ratio = ind["vol_ratio"]

    n = len(zscore)
    idx = zscore.index

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = zscore.to_numpy()
    vr_vals = vol_ratio.to_numpy()

    vol_ok = vr_vals <= vol_mult  # filtro: sin expansion de volatilidad
    long_entry_cond = (z_vals < -z_entry) & vol_ok
    short_entry_cond = (z_vals > z_entry) & vol_ok

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for t in range(n):
        if position == 0:
            if long_entry_cond[t]:
                entradas_largo[t] = True
                position = 1
                bars_held = 0
            elif short_entry_cond[t]:
                entradas_corto[t] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            z = z_vals[t]
            exit_signal = (not np.isnan(z) and z >= -z_exit) or bars_held >= hold_max
            if exit_signal:
                salidas_largo[t] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            z = z_vals[t]
            exit_signal = (not np.isnan(z) and z <= z_exit) or bars_held >= hold_max
            if exit_signal:
                salidas_corto[t] = True
                position = 0
                bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto