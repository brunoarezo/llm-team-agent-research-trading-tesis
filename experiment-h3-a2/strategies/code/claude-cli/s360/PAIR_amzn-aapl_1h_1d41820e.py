import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (20, 150, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
    "vol_min_pct": (5.0, 40.0, "float"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = (high - low).abs()
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df_a, df_b, z_window, z_entrada, z_salida, hold_max, vol_min_pct):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx].copy()
    b = df_b.loc[idx].copy()

    log_ratio = np.log(a["close"] / b["close"])

    mean = log_ratio.rolling(window=z_window, min_periods=z_window).mean()
    std = log_ratio.rolling(window=z_window, min_periods=z_window).std()

    z = (log_ratio - mean) / std.replace(0.0, np.nan)

    tr_a = _true_range(a)
    tr_b = _true_range(b)
    joint_range = tr_a + tr_b
    joint_vol = joint_range.rolling(window=z_window, min_periods=z_window).mean()

    vol_rank = joint_vol.expanding(min_periods=z_window).apply(
        lambda s: (s <= s.iloc[-1]).mean(), raw=False
    )

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["joint_vol"] = joint_vol
    out["vol_rank_pct"] = vol_rank * 100.0

    return out


def generate_signals(df_a, df_b, z_window, z_entrada, z_salida, hold_max, vol_min_pct):
    ind = indicators(df_a, df_b, z_window, z_entrada, z_salida, hold_max, vol_min_pct)
    idx = ind.index

    z = ind["z"]
    vol_rank_pct = ind["vol_rank_pct"]

    valid = z.notna() & vol_rank_pct.notna()
    vol_ok = valid & (vol_rank_pct >= vol_min_pct)

    raw_long_entry = vol_ok & (z < -z_entrada)
    raw_short_entry = vol_ok & (z > z_entrada)
    exit_zone = valid & (z.abs() <= z_salida)

    n = len(idx)
    long_entries = np.zeros(n, dtype=bool)
    long_exits = np.zeros(n, dtype=bool)
    short_entries = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

    raw_long_entry_vals = raw_long_entry.to_numpy()
    raw_short_entry_vals = raw_short_entry.to_numpy()
    exit_zone_vals = exit_zone.to_numpy()
    valid_vals = valid.to_numpy()

    position = 0
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            if position != 0:
                bars_in_pos += 1
                if bars_in_pos >= hold_max:
                    if position == 1:
                        long_exits[i] = True
                    else:
                        short_exits[i] = True
                    position = 0
                    bars_in_pos = 0
            continue

        if position == 0:
            if raw_long_entry_vals[i]:
                long_entries[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_entry_vals[i]:
                short_entries[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if exit_zone_vals[i] or bars_in_pos >= hold_max:
                long_exits[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_zone_vals[i] or bars_in_pos >= hold_max:
                short_exits[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(long_entries, index=idx)
    salidas_largo = pd.Series(long_exits, index=idx)
    entradas_corto = pd.Series(short_entries, index=idx)
    salidas_corto = pd.Series(short_exits, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto