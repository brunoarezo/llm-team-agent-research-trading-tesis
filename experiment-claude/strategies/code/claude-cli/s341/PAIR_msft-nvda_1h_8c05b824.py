import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (60, 200, "int"),
    "spread_len": (5, 30, "int"),
    "z_len": (100, 400, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
}


def _normalized_spread(df_a, df_b, vol_len, spread_len):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a / close_a.shift(1))
    r_b = np.log(close_b / close_b.shift(1))

    vol_a = r_a.rolling(vol_len, min_periods=vol_len).std()
    vol_b = r_b.rolling(vol_len, min_periods=vol_len).std()

    r_a_norm = r_a / vol_a
    r_b_norm = r_b / vol_b

    diff = r_a_norm - r_b_norm
    spread = diff.rolling(spread_len, min_periods=spread_len).sum()

    return spread


def indicators(df_a, df_b, vol_len, spread_len, z_len, z_entry, z_exit):
    spread = _normalized_spread(df_a, df_b, vol_len, spread_len)

    spread_mean = spread.rolling(z_len, min_periods=z_len).mean()
    spread_std = spread.rolling(z_len, min_periods=z_len).std()

    z = (spread - spread_mean) / spread_std

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, vol_len, spread_len, z_len, z_entry, z_exit):
    ind = indicators(df_a, df_b, vol_len, spread_len, z_len, z_entry, z_exit)
    z = ind["z"]

    valid = z.notna()

    entries_long = valid & (z < -z_entry)
    entries_short = valid & (z > z_entry)

    exit_cond = valid & (z.abs() < z_exit)

    exits_long = exit_cond.copy()
    exits_short = exit_cond.copy()

    # Garantizar exclusividad entre entradas largo/corto
    overlap_entries = entries_long & entries_short
    entries_long = entries_long & ~overlap_entries
    entries_short = entries_short & ~overlap_entries

    # Garantizar exclusividad entre entrada y salida de un mismo lado en la misma barra
    exits_long = exits_long & ~entries_long
    exits_short = exits_short & ~entries_short

    entries_long = entries_long.fillna(False)
    exits_long = exits_long.fillna(False)
    entries_short = entries_short.fillna(False)
    exits_short = exits_short.fillna(False)

    return entries_long, exits_long, entries_short, exits_short