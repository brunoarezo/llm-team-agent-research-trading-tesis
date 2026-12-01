import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_bars": (6, 60, "int"),
    "vol_bars": (20, 120, "int"),
    "z_in": (0.3, 2.0, "float"),
    "hold_bars": (4, 36, "int"),
    "stop_bars": (4, 24, "int"),
}


def indicators(df, mom_bars, vol_bars, z_in, hold_bars, stop_bars):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    sigma_1bar = log_ret.rolling(vol_bars).std()
    sigma_scaled = sigma_1bar * np.sqrt(mom_bars)

    mom_ret = close / close.shift(mom_bars) - 1.0

    z_score = mom_ret / sigma_scaled.replace(0, np.nan)

    confirm_bar = (close > close.shift(1)).astype(float)

    rolling_low_prior = close.shift(1).rolling(stop_bars).min()

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "sigma_scaled": sigma_scaled,
            "mom_ret": mom_ret,
            "z_score": z_score,
            "confirm_bar": confirm_bar,
            "rolling_low_prior": rolling_low_prior,
        },
        index=df.index,
    )
    return out


def generate_signals(df, mom_bars, vol_bars, z_in, hold_bars, stop_bars):
    close = df["close"]
    ind = indicators(df, mom_bars, vol_bars, z_in, hold_bars, stop_bars)

    z_score = ind["z_score"]
    confirm_bar = ind["confirm_bar"]
    rolling_low_prior = ind["rolling_low_prior"]

    valid = z_score.notna() & rolling_low_prior.notna()

    raw_entry = valid & (z_score > z_in) & (confirm_bar > 0)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_stop_level = np.nan

    raw_entry_arr = raw_entry.to_numpy()
    z_arr = z_score.to_numpy()
    close_arr = close.to_numpy()
    stop_ref_arr = rolling_low_prior.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                in_position = True
                bars_in_trade = 0
                entry_stop_level = stop_ref_arr[i]
                entries_arr[i] = True
        else:
            bars_in_trade += 1

            z_now = z_arr[i]
            momentum_reversed = (not np.isnan(z_now)) and (z_now < 0.0)
            stop_hit = (not np.isnan(entry_stop_level)) and (close_arr[i] < entry_stop_level)
            time_up = bars_in_trade >= hold_bars

            if momentum_reversed or stop_hit or time_up:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                entry_stop_level = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits