import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_flow": (5, 18, "int"),
    "k_imb": (0.6, 1.4, "float"),
    "j_exit": (3, 12, "int"),
    "hold_max": (8, 20, "int"),
}


def indicators(df, w_flow, k_imb, j_exit, hold_max):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    up_vol = volume.where(close > open_, 0.0)
    down_vol = volume.where(close < open_, 0.0)

    sum_up = up_vol.rolling(window=w_flow, min_periods=w_flow).sum()
    sum_down = down_vol.rolling(window=w_flow, min_periods=w_flow).sum()
    sum_total = volume.rolling(window=w_flow, min_periods=w_flow).sum()

    imb = (sum_up - sum_down) / sum_total.replace(0.0, np.nan)

    mu_100 = imb.shift(1).rolling(window=100, min_periods=100).mean()
    sd_100 = imb.shift(1).rolling(window=100, min_periods=100).std()

    z_imb = (imb - mu_100) / sd_100.replace(0.0, np.nan)

    prev_close_min = close.shift(1).rolling(window=j_exit, min_periods=j_exit).min()

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - close.shift(1)).abs()
    tr3 = (df["low"] - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["imb"] = imb
    out["mu_100"] = mu_100
    out["sd_100"] = sd_100
    out["z_imb"] = z_imb
    out["prev_close_min"] = prev_close_min
    out["atr14"] = atr14
    return out


def generate_signals(df, w_flow, k_imb, j_exit, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, w_flow, k_imb, j_exit, hold_max)
    z_imb = ind["z_imb"]
    sd_100 = ind["sd_100"]
    prev_close_min = ind["prev_close_min"]
    atr14 = ind["atr14"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    open_vals = open_.values
    z_vals = z_imb.values
    sd_vals = sd_100.values
    pcm_vals = prev_close_min.values
    atr_vals = atr14.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if (
                not np.isnan(z_vals[i])
                and not np.isnan(sd_vals[i])
                and sd_vals[i] > 0
                and z_vals[i] >= k_imb
            ):
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                stop_level = entry_price - 2.5 * atr_vals[i] if not np.isnan(atr_vals[i]) else np.nan
        else:
            bars_held = i - entry_idx
            exit_now = False

            if not np.isnan(stop_level) and open_vals[i] < stop_level:
                exit_now = True
            elif not np.isnan(stop_level) and close_vals[i] <= stop_level:
                exit_now = True
            elif not np.isnan(pcm_vals[i]) and close_vals[i] < pcm_vals[i]:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_level = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s