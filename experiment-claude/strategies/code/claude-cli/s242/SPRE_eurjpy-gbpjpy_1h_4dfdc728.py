import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (10, 100, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "max_bars": (5, 60, "int"),
}


def _aligned_spread(df_a, df_b):
    common_idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]
    valid = close_a.notna() & close_b.notna() & (close_a > 0) & (close_b > 0)
    close_a = close_a[valid]
    close_b = close_b[valid]
    spread = np.log(close_a) - np.log(close_b)
    return spread


def indicators(df_a, df_b, z_window, entry_z, exit_z, vol_mult, max_bars):
    spread = _aligned_spread(df_a, df_b)

    spread_mean = spread.rolling(z_window, min_periods=z_window).mean()
    spread_std = spread.rolling(z_window, min_periods=z_window).std()
    z = (spread - spread_mean) / spread_std

    long_window = max(z_window * 5, z_window + 1)
    vol_avg = spread_std.rolling(long_window, min_periods=long_window).mean()
    vol_ratio = spread_std / vol_avg
    regime_ok = vol_ratio < vol_mult

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["regime_ok"] = regime_ok.astype(float)
    out["entry_threshold"] = float(entry_z)
    out["exit_threshold"] = float(exit_z)
    out["max_bars_param"] = float(max_bars)

    out = out.reindex(df_a.index)
    return out


def generate_signals(df_a, df_b, z_window, entry_z, exit_z, vol_mult, max_bars):
    ind = indicators(df_a, df_b, z_window, entry_z, exit_z, vol_mult, max_bars)

    z = ind["z"]
    regime_ok = ind["regime_ok"] > 0.5

    raw_entry_long = (z < -entry_z) & regime_ok
    raw_entry_short = (z > entry_z) & regime_ok
    raw_exit_long = z > -exit_z
    raw_exit_short = z < exit_z

    idx = z.index
    n = len(idx)
    el = raw_entry_long.to_numpy()
    es = raw_entry_short.to_numpy()
    xl = raw_exit_long.to_numpy()
    xs = raw_exit_short.to_numpy()
    zval = z.to_numpy()

    out_entries_long = np.zeros(n, dtype=bool)
    out_entries_short = np.zeros(n, dtype=bool)
    out_exits_long = np.zeros(n, dtype=bool)
    out_exits_short = np.zeros(n, dtype=bool)

    state = 0
    bars_held = 0
    mb = int(max_bars)

    for i in range(n):
        if np.isnan(zval[i]):
            continue
        if state == 0:
            if el[i]:
                state = 1
                bars_held = 0
                out_entries_long[i] = True
            elif es[i]:
                state = -1
                bars_held = 0
                out_entries_short[i] = True
        elif state == 1:
            bars_held += 1
            if xl[i] or bars_held >= mb:
                out_exits_long[i] = True
                state = 0
                bars_held = 0
        elif state == -1:
            bars_held += 1
            if xs[i] or bars_held >= mb:
                out_exits_short[i] = True
                state = 0
                bars_held = 0

    entries_long = pd.Series(out_entries_long, index=idx).reindex(df_a.index, fill_value=False)
    entries_short = pd.Series(out_entries_short, index=idx).reindex(df_a.index, fill_value=False)
    exits_long = pd.Series(out_exits_long, index=idx).reindex(df_a.index, fill_value=False)
    exits_short = pd.Series(out_exits_short, index=idx).reindex(df_a.index, fill_value=False)

    return entries_long, exits_long, entries_short, exits_short