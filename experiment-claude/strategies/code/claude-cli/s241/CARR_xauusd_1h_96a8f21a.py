import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (10, 20, "int"),
    "ma_n": (10, 60, "int"),
    "banda_k": (0.3, 2.5, "float"),
    "vol_n": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_entrada, ma_n, banda_k, vol_n, hold_bars):
    close = df["close"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    std = close.rolling(ma_n, min_periods=ma_n).std()
    dist_z = (close - ma) / std.replace(0, np.nan)

    ret = close.pct_change()
    vol = ret.rolling(vol_n, min_periods=vol_n).std()
    vol_median200 = vol.rolling(200, min_periods=200).median()

    hour = df.index.hour
    es_hora_entrada = pd.Series(hour == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["dist_z"] = dist_z
    out["vol"] = vol
    out["vol_median200"] = vol_median200
    out["es_hora_entrada"] = es_hora_entrada
    return out


def generate_signals(df, hora_entrada, ma_n, banda_k, vol_n, hold_bars):
    ind = indicators(df, hora_entrada, ma_n, banda_k, vol_n, hold_bars)

    dist_z_prev = ind["dist_z"].shift(1)
    vol_prev = ind["vol"].shift(1)
    vol_median200_prev = ind["vol_median200"].shift(1)

    estructura_estable = dist_z_prev.abs() <= banda_k
    vol_baja = vol_prev < vol_median200_prev

    entries = (
        ind["es_hora_entrada"]
        & estructura_estable
        & vol_baja
        & dist_z_prev.notna()
        & vol_median200_prev.notna()
    )

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]
    exit_positions = entry_positions + hold_bars

    exits = np.zeros(n, dtype=bool)
    valid = exit_positions < n
    exits[exit_positions[valid]] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits