import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_len": (10, 60, "int"),
    "ma_len": (20, 150, "int"),
    "trail_pct": (0.03, 0.20, "float"),
}


def indicators(df, donchian_len, ma_len, trail_pct):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    upper_channel = high.rolling(donchian_len).max().shift(1)
    lower_channel = low.rolling(donchian_len).min().shift(1)
    ma = close.rolling(ma_len).mean()

    breakout_now = close > upper_channel
    breakout_prev = breakout_now.shift(1).fillna(False)
    direction_up = close > close.shift(1)
    persistence_ok = breakout_prev | direction_up
    regime_up = close > ma

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["ma"] = ma
    out["breakout_now"] = breakout_now
    out["persistence_ok"] = persistence_ok
    out["regime_up"] = regime_up
    out["trail_pct"] = trail_pct
    return out


def generate_signals(df, donchian_len, ma_len, trail_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    upper_channel = high.rolling(donchian_len).max().shift(1)
    lower_channel = low.rolling(donchian_len).min().shift(1)
    ma = close.rolling(ma_len).mean()

    breakout_now = close > upper_channel
    breakout_prev = breakout_now.shift(1).fillna(False)
    direction_up = close > close.shift(1)
    persistence_ok = breakout_prev | direction_up
    regime_up = close > ma

    entry_cond = breakout_now & persistence_ok & regime_up
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max_close = -np.inf

    close_vals = close.values
    lower_vals = lower_channel.values
    entry_vals = entry_cond.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                running_max_close = close_vals[i]
        else:
            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]

            trail_stop = running_max_close * (1 - trail_pct)
            reverse_channel = lower_vals[i]

            exit_trigger = close_vals[i] < trail_stop
            if not np.isnan(reverse_channel):
                exit_trigger = exit_trigger or (close_vals[i] < reverse_channel)

            if exit_trigger:
                exits.iloc[i] = True
                in_position = False
                running_max_close = -np.inf

    return entries, exits