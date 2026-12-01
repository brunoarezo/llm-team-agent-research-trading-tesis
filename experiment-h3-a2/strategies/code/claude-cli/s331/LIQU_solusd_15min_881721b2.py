import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (20, 120, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "target_frac": (0.5, 4.0, "float"),
    "hold_max": (4, 96, "int"),
    "range_pct": (0.80, 0.98, "float"),
}


def indicators(df, vol_window, k_sigma, target_frac, hold_max, range_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    # sigma computed on the vol_window bars strictly BEFORE the current bar
    sigma = log_ret.shift(1).rolling(window=vol_window, min_periods=vol_window).std()

    bar_range = (high - low) / close

    # rolling percentile rank of bar_range within past vol_window bars, excluding current bar
    range_percentile = bar_range.rolling(window=vol_window, min_periods=vol_window).apply(
        lambda x: (x.iloc[:-1] < x.iloc[-1]).mean() if len(x) > 1 else np.nan,
        raw=False,
    )

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["bar_range"] = bar_range
    out["range_percentile"] = range_percentile
    return out


def generate_signals(df, vol_window, k_sigma, target_frac, hold_max, range_pct):
    close = df["close"]
    ind = indicators(df, vol_window, k_sigma, target_frac, hold_max, range_pct)
    log_ret = ind["log_ret"]
    sigma = ind["sigma"]
    range_percentile = ind["range_percentile"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    crash_condition = (log_ret <= -k_sigma * sigma) & (range_percentile >= range_pct)
    crash_condition = crash_condition.fillna(False)

    in_position = False
    entry_price = np.nan
    entry_sigma = np.nan
    bars_in_trade = 0

    close_vals = close.values
    crash_vals = crash_condition.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_vals[i]
            take_profit = c > entry_price * (1 + target_frac * entry_sigma)
            stop_loss = c < entry_price * (1 - 3 * target_frac * entry_sigma)
            time_exit = bars_in_trade >= hold_max

            if take_profit or stop_loss or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_sigma = np.nan
                bars_in_trade = 0
        else:
            if crash_vals[i]:
                s = sigma.iloc[i]
                if pd.notna(s) and s > 0:
                    entries.iloc[i] = True
                    in_position = True
                    entry_price = close_vals[i]
                    entry_sigma = s
                    bars_in_trade = 0

    return entries, exits