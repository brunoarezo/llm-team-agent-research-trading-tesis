import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_win": (20, 200, "int"),
}


def _log_spread(df_a, df_b):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.reindex(idx)
    close_b = close_b.reindex(idx)
    return np.log(close_a) - np.log(close_b)


def indicators(df_a, df_b, z_win, z_entry, hold_max, vol_win):
    spread = _log_spread(df_a, df_b)

    mean = spread.rolling(window=z_win, min_periods=z_win).mean()
    std = spread.rolling(window=z_win, min_periods=z_win).std()
    zscore = (spread - mean) / std

    ret = spread.diff()
    realized_vol = ret.rolling(window=z_win, min_periods=z_win).std()
    vol_median = realized_vol.rolling(window=vol_win, min_periods=vol_win).median()

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["low_vol_regime"] = realized_vol < vol_median

    return out


def generate_signals(df_a, df_b, z_win, z_entry, hold_max, vol_win):
    ind = indicators(df_a, df_b, z_win, z_entry, hold_max, vol_win)
    idx = ind.index

    zscore = ind["zscore"]
    low_vol = ind["low_vol_regime"].fillna(False)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    z_vals = zscore.to_numpy()
    lv_vals = low_vol.to_numpy()
    valid = ~np.isnan(z_vals)

    for i in range(len(idx)):
        if not valid[i]:
            continue

        z = z_vals[i]
        prev_position = position

        if position == 0:
            if lv_vals[i] and z < -z_entry:
                position = 1
                bars_in_trade = 0
                entries_long.iloc[i] = True
            elif lv_vals[i] and z > z_entry:
                position = -1
                bars_in_trade = 0
                entries_short.iloc[i] = True
        elif position == 1:
            bars_in_trade += 1
            crossed_zero = z >= 0
            timed_out = bars_in_trade >= hold_max
            if crossed_zero or timed_out:
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            crossed_zero = z <= 0
            timed_out = bars_in_trade >= hold_max
            if crossed_zero or timed_out:
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

        # sanity: never entry-long and entry-short on same bar (mutually exclusive by construction)
        _ = prev_position

    return entries_long, exits_long, entries_short, exits_short