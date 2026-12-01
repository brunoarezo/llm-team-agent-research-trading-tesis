import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (5, 40, "int"),
    "pct_thr": (0.10, 0.40, "float"),
    "vol_mult": (0.8, 2.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, vol_len, pct_thr, vol_mult, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    returns = close.pct_change()

    realized_vol = returns.rolling(vol_len).std()

    vol_percentile = realized_vol.rolling(250, min_periods=vol_len).apply(
        lambda x: (x < x.iloc[-1]).mean(), raw=False
    )

    vol_median_250 = realized_vol.rolling(250, min_periods=vol_len).median()

    rolling_high = high.rolling(vol_len).max()
    rolling_high_prev = rolling_high.shift(1)

    vol_mean_50 = volume.rolling(50).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    recent_low_3 = low.rolling(3).min()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    out["vol_median_250"] = vol_median_250
    out["rolling_high_prev"] = rolling_high_prev
    out["vol_mean_50"] = vol_mean_50
    out["atr14"] = atr14
    out["recent_low_3"] = recent_low_3

    return out


def generate_signals(df, vol_len, pct_thr, vol_mult, max_hold):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, vol_len, pct_thr, vol_mult, max_hold)

    compression = ind["vol_percentile"] <= pct_thr
    breakout = close > ind["rolling_high_prev"]
    volume_confirm = volume > (vol_mult * ind["vol_mean_50"])

    entries = (compression & breakout & volume_confirm).fillna(False)

    vol_expansion_back = ind["realized_vol"] > ind["vol_median_250"]
    price_fade = close < ind["recent_low_3"]
    exit_condition = (vol_expansion_back & price_fade).fillna(False)

    entries_arr = entries.to_numpy()
    exit_cond_arr = exit_condition.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr14"].to_numpy()

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_hit = not np.isnan(stop_price) and close_arr[i] < stop_price
            time_hit = bars_held >= max_hold
            signal_exit = exit_cond_arr[i]

            if stop_hit or time_hit or signal_exit:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                entry_price = np.nan
                stop_price = np.nan
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0
                entry_price = close_arr[i]
                atr_val = atr_arr[i]
                if not np.isnan(atr_val):
                    stop_price = entry_price - 2.0 * atr_val
                else:
                    stop_price = np.nan

    entries_series = pd.Series(entries_arr, index=df.index)
    exits_series = pd.Series(exits_arr, index=df.index)

    return entries_series, exits_series