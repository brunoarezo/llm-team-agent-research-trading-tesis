import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (2, 10, "int"),
    "idx_thresh": (0.0005, 0.01, "float"),
    "close_pos_thresh": (0.2, 0.5, "float"),
    "vol_mult": (0.7, 2.0, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df_a, df_b, lookback_bars, idx_thresh, close_pos_thresh, vol_mult, hold_bars):
    # df_a = jpm, df_b = sp500
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx].copy()
    b = df_b.loc[idx].copy()

    ret_a = a["close"].pct_change(lookback_bars)
    ret_b = b["close"].pct_change(lookback_bars)

    residual = ret_a - ret_b

    rng = (a["high"] - a["low"]).replace(0, np.nan)
    close_pos = (a["close"] - a["low"]) / rng

    vol_ma50 = a["volume"].rolling(50, min_periods=10).mean()
    vol_ratio = a["volume"] / vol_ma50

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["residual"] = residual
    out["close_pos"] = close_pos
    out["vol_ratio"] = vol_ratio

    return out


def generate_signals(df_a, df_b, lookback_bars, idx_thresh, close_pos_thresh, vol_mult, hold_bars):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx].copy()
    b = df_b.loc[idx].copy()

    ind = indicators(df_a, df_b, lookback_bars, idx_thresh, close_pos_thresh, vol_mult, hold_bars)

    ret_a = ind["ret_a"]
    ret_b = ind["ret_b"]
    close_pos = ind["close_pos"]
    vol_ratio = ind["vol_ratio"]

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    in_position = False
    entry_bar = -1
    entry_residual_sign = 0

    ret_a_vals = ret_a.values
    ret_b_vals = ret_b.values
    close_pos_vals = close_pos.values
    vol_ratio_vals = vol_ratio.values

    for i in range(n):
        if not in_position:
            if (
                not np.isnan(ret_a_vals[i])
                and not np.isnan(ret_b_vals[i])
                and not np.isnan(close_pos_vals[i])
                and not np.isnan(vol_ratio_vals[i])
            ):
                idx_up_strong = ret_b_vals[i] > idx_thresh
                jpm_lag = ret_a_vals[i] < 0.0
                no_info_expansion = vol_ratio_vals[i] <= vol_mult
                price_near_low = close_pos_vals[i] < close_pos_thresh

                if idx_up_strong and jpm_lag and no_info_expansion and price_near_low:
                    entries_long.iloc[i] = True
                    in_position = True
                    entry_bar = i
                    entry_residual_sign = -1  # jpm lagging at entry
        else:
            bars_held = i - entry_bar
            residual_now = ret_a_vals[i] - ret_b_vals[i] if not (
                np.isnan(ret_a_vals[i]) or np.isnan(ret_b_vals[i])
            ) else np.nan

            residual_recovered = (
                not np.isnan(residual_now) and residual_now >= 0.0
            )
            time_exit = bars_held >= hold_bars

            if residual_recovered or time_exit:
                exits_long.iloc[i] = True
                in_position = False
                entry_bar = -1
                entry_residual_sign = 0

    return entries_long, exits_long, entries_short, exits_short