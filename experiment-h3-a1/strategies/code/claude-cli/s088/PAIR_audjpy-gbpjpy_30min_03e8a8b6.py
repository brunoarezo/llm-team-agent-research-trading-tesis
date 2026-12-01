import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_med": (20, 200, "int"),
    "n_vol": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_zscore(df_a, df_b, n_med, n_vol):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    median_spread = spread.rolling(window=n_med, min_periods=n_med).median()
    std_spread = spread.rolling(window=n_vol, min_periods=n_vol).std()

    zscore = (spread - median_spread) / std_spread.replace(0.0, np.nan)

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    vol_a = ret_a.rolling(window=n_vol, min_periods=n_vol).std()
    vol_b = ret_b.rolling(window=n_vol, min_periods=n_vol).std()
    joint_vol = np.sqrt(vol_a ** 2 + vol_b ** 2)

    joint_vol_pct = joint_vol.rolling(window=500, min_periods=100).apply(
        lambda x: (x[-1] > x[:-1]).mean() if len(x) > 1 else np.nan, raw=True
    )

    return spread, median_spread, std_spread, zscore, joint_vol, joint_vol_pct


def indicators(df_a, df_b, n_med, n_vol, z_entry, z_exit, hold_max):
    spread, median_spread, std_spread, zscore, joint_vol, joint_vol_pct = _spread_zscore(
        df_a, df_b, n_med, n_vol
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["median_spread"] = median_spread
    out["std_spread"] = std_spread
    out["zscore"] = zscore
    out["joint_vol"] = joint_vol
    out["joint_vol_pct"] = joint_vol_pct
    out["regime_ok"] = joint_vol_pct <= 0.80
    return out


def generate_signals(df_a, df_b, n_med, n_vol, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, n_med, n_vol, z_entry, z_exit, hold_max)
    zscore = ind["zscore"]
    regime_ok = ind["regime_ok"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    regime_vals = regime_ok.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    entradas_largo_np = np.zeros(n, dtype=bool)
    salidas_largo_np = np.zeros(n, dtype=bool)
    entradas_corto_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    for i in range(n):
        z = z_vals[i]
        ok = regime_vals[i]

        if np.isnan(z):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if ok and z <= -z_entry:
                position = 1
                bars_in_pos = 0
                entradas_largo_np[i] = True
            elif ok and z >= z_entry:
                position = -1
                bars_in_pos = 0
                entradas_corto_np[i] = True
        elif position == 1:
            bars_in_pos += 1
            if z >= -z_exit or bars_in_pos >= hold_max:
                salidas_largo_np[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if z <= z_exit or bars_in_pos >= hold_max:
                salidas_corto_np[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo_np, index=idx)
    salidas_largo = pd.Series(salidas_largo_np, index=idx)
    entradas_corto = pd.Series(entradas_corto_np, index=idx)
    salidas_corto = pd.Series(salidas_corto_np, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto