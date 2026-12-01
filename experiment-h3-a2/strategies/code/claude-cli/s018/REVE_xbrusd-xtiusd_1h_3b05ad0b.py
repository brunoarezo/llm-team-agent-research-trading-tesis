import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ref": (20, 200, "int"),
    "k_banda": (1.0, 3.0, "float"),
    "n_mov": (3, 30, "int"),
    "d_min": (0.5, 3.0, "float"),
    "hold_bars": (5, 100, "int"),
}


def _align(df_a, df_b):
    common_idx = df_a.index.intersection(df_b.index)
    common_idx = common_idx.sort_values()
    a = df_a.loc[common_idx].copy()
    b = df_b.loc[common_idx].copy()
    return a, b, common_idx


def indicators(df_a, df_b, n_ref, k_banda, n_mov, d_min, hold_bars):
    a, b, common_idx = _align(df_a, df_b)

    close_a = a["close"].astype(float)
    close_b = b["close"].astype(float)

    ratio = close_a / close_b

    ratio_mean = ratio.rolling(window=n_ref, min_periods=n_ref).mean()
    ratio_std = ratio.rolling(window=n_ref, min_periods=n_ref).std()

    upper_band = ratio_mean + k_banda * ratio_std
    lower_band = ratio_mean - k_banda * ratio_std

    ret1_a = close_a.pct_change()
    ret1_b = close_b.pct_change()
    diff1 = ret1_a - ret1_b
    diff1_std = diff1.rolling(window=n_ref, min_periods=n_ref).std()

    ret_n_a = close_a.pct_change(periods=n_mov)
    ret_n_b = close_b.pct_change(periods=n_mov)
    diff_n = ret_n_a - ret_n_b

    scale = diff1_std * math.sqrt(float(n_mov))
    dislocation_threshold = d_min * scale

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "ratio_mean": ratio_mean,
            "ratio_std": ratio_std,
            "upper_band": upper_band,
            "lower_band": lower_band,
            "diff_n": diff_n,
            "dislocation_threshold": dislocation_threshold,
        },
        index=common_idx,
    )
    return out


def generate_signals(df_a, df_b, n_ref, k_banda, n_mov, d_min, hold_bars):
    ind = indicators(df_a, df_b, n_ref, k_banda, n_mov, d_min, hold_bars)

    ratio = ind["ratio"]
    ratio_mean = ind["ratio_mean"]
    lower_band = ind["lower_band"]
    upper_band = ind["upper_band"]
    diff_n = ind["diff_n"]
    dislocation_threshold = ind["dislocation_threshold"]

    idx = ratio.index
    n = len(idx)

    below_band = (ratio < lower_band).fillna(False)
    above_band = (ratio > upper_band).fillna(False)
    has_dislocation = (diff_n.abs() > dislocation_threshold).fillna(False)

    below_persist = below_band & below_band.shift(1).fillna(False)
    above_persist = above_band & above_band.shift(1).fillna(False)

    raw_long_entry = (below_persist & has_dislocation).to_numpy(copy=True)
    raw_short_entry = (above_persist & has_dislocation).to_numpy(copy=True)

    ratio_vals = ratio.to_numpy(copy=True)
    mean_vals = ratio_mean.to_numpy(copy=True)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_held = 0

    for t in range(n):
        r = ratio_vals[t]
        m = mean_vals[t]
        valid = not (np.isnan(r) or np.isnan(m))

        if position == 1:
            bars_held += 1
            revert = valid and (r > m)
            timed_out = bars_held >= hold_bars
            if revert or timed_out:
                exits_long[t] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            revert = valid and (r < m)
            timed_out = bars_held >= hold_bars
            if revert or timed_out:
                exits_short[t] = True
                position = 0
                bars_held = 0
        else:
            if raw_long_entry[t]:
                entries_long[t] = True
                position = 1
                bars_held = 0
            elif raw_short_entry[t]:
                entries_short[t] = True
                position = -1
                bars_held = 0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto