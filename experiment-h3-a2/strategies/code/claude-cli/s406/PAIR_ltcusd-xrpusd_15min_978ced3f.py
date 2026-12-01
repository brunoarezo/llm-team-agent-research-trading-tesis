import numpy as np
import pandas as pd

PARAM_SPACE = {
    "norm_len": (10, 150, "int"),
    "z_len": (40, 300, "int"),
    "z_entry": (1.5, 3.5, "float"),
    "vol_min": (1.0, 5.0, "float"),
    "hold_max": (10, 150, "int"),
}

_COST_RT = 0.0036  # 36 bps de ida y vuelta combinado


def _resid_z(df_a, df_b, norm_len, z_len):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    norm_a = close_a / close_a.shift(norm_len)
    norm_b = close_b / close_b.shift(norm_len)
    resid = norm_a - norm_b

    mean = resid.rolling(window=z_len, min_periods=z_len).mean()
    std = resid.rolling(window=z_len, min_periods=z_len).std()

    z = (resid - mean) / std
    z = z.replace([np.inf, -np.inf], np.nan)

    return resid, mean, std, z


def indicators(df_a, df_b, norm_len, z_len, z_entry, vol_min, hold_max):
    resid, mean, std, z = _resid_z(df_a, df_b, norm_len, z_len)

    vol_ratio = std / _COST_RT

    out = pd.DataFrame(index=df_a.index)
    out["norm_a"] = df_a["close"].astype(float) / df_a["close"].astype(float).shift(norm_len)
    out["norm_b"] = df_b["close"].astype(float) / df_b["close"].astype(float).shift(norm_len)
    out["resid"] = resid
    out["resid_mean"] = mean
    out["resid_std"] = std
    out["zscore"] = z
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, norm_len, z_len, z_entry, vol_min, hold_max):
    resid, mean, std, z = _resid_z(df_a, df_b, norm_len, z_len)

    vol_ratio = std / _COST_RT
    vol_ok = (vol_ratio >= vol_min).to_numpy(copy=True)

    z_vals = z.to_numpy(copy=True)
    valid = ~np.isnan(z_vals)

    n = len(z_vals)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if position == 0:
            if vol_ok[i] and zi <= -z_entry:
                entries_long[i] = True
                position = 1
                bars_in_trade = 0
            elif vol_ok[i] and zi >= z_entry:
                entries_short[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if zi >= 0.0 or bars_in_trade >= hold_max:
                exits_long[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if zi <= 0.0 or bars_in_trade >= hold_max:
                exits_short[i] = True
                position = 0
                bars_in_trade = 0

    idx = df_a.index
    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto