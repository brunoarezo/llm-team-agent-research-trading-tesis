import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_umbral": (1.0, 4.0, "float"),
    "vol_len": (10, 150, "int"),
    "tick_mult": (1.0, 4.0, "float"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, caida_umbral, vol_len, tick_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(vol_len, min_periods=vol_len).std()
    vol_mean = volume.rolling(vol_len, min_periods=vol_len).mean()

    drop_threshold = -caida_umbral * ret_std
    vol_threshold = tick_mult * vol_mean
    bar_range = high - low
    upper_third_level = low + 0.66 * bar_range

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["drop_threshold"] = drop_threshold
    out["volume"] = volume
    out["vol_mean"] = vol_mean
    out["vol_threshold"] = vol_threshold
    out["close"] = close
    out["upper_third_level"] = upper_third_level
    out["bar_range"] = bar_range
    return out


def generate_signals(df, caida_umbral, vol_len, tick_mult, hold_bars):
    ind = indicators(df, caida_umbral, vol_len, tick_mult, hold_bars)

    cond_a = ind["ret"] < ind["drop_threshold"]
    cond_b = ind["volume"] > ind["vol_threshold"]
    cond_c = ind["close"] > ind["upper_third_level"]
    valid = ind["ret_std"].notna() & ind["vol_mean"].notna() & (ind["bar_range"] > 0)

    raw_entries = (cond_a & cond_b & cond_c & valid).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].to_numpy()
    prev_close_vals = df["close"].shift(1).to_numpy()
    raw_vals = raw_entries.to_numpy()

    n = len(df)
    in_position = False
    recovery_level = np.nan
    exit_target = -1

    for i in range(n):
        if not in_position:
            if raw_vals[i] and not np.isnan(prev_close_vals[i]):
                entries.iat[i] = True
                in_position = True
                recovery_level = prev_close_vals[i]
                exit_target = i + hold_bars
        else:
            recovered = close_vals[i] >= recovery_level
            timed_out = i >= exit_target
            if recovered or timed_out:
                exits.iat[i] = True
                in_position = False
                recovery_level = np.nan
                exit_target = -1

    return entries, exits