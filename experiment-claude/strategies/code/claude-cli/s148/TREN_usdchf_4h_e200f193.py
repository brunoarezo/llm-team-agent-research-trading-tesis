import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 80, "int"),
    "slope_n": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "atr_mult": (2.0, 6.0, "float"),
}


def indicators(df, donchian_n, slope_n, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_upper = close.shift(1).rolling(donchian_n).max()
    half_n = max(int(donchian_n // 2), 1)
    donchian_lower_half = close.shift(1).rolling(half_n).min()

    slope_ma = close.rolling(slope_n).mean()
    half_slope = max(int(slope_n // 2), 1)
    slope_ma_ref = slope_ma.shift(half_slope)

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_upper"] = donchian_upper
    out["donchian_lower_half"] = donchian_lower_half
    out["slope_ma"] = slope_ma
    out["slope_ma_ref"] = slope_ma_ref
    out["atr"] = atr
    out["atr_mult"] = atr_mult
    return out


def generate_signals(df, donchian_n, slope_n, atr_n, atr_mult):
    close = df["close"]

    ind = indicators(df, donchian_n, slope_n, atr_n, atr_mult)
    donchian_upper = ind["donchian_upper"]
    donchian_lower_half = ind["donchian_lower_half"]
    slope_ma = ind["slope_ma"]
    slope_ma_ref = ind["slope_ma_ref"]
    atr = ind["atr"]

    breakout = close > donchian_upper
    positive_slope = (close > slope_ma) & (slope_ma > slope_ma_ref)

    entries = breakout & positive_slope
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    highest_since_entry = -np.inf

    close_vals = close.values
    donchian_lower_half_vals = donchian_lower_half.values
    atr_vals = atr.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            if close_vals[i] > highest_since_entry:
                highest_since_entry = close_vals[i]

            trailing_stop_hit = False
            if not np.isnan(atr_vals[i]):
                trailing_stop = highest_since_entry - atr_mult * atr_vals[i]
                if close_vals[i] < trailing_stop:
                    trailing_stop_hit = True

            channel_exit_hit = False
            if not np.isnan(donchian_lower_half_vals[i]):
                if close_vals[i] < donchian_lower_half_vals[i]:
                    channel_exit_hit = True

            if trailing_stop_hit or channel_exit_hit:
                exits.iloc[i] = True
                in_position = False
                highest_since_entry = -np.inf
        else:
            if entries_vals[i]:
                in_position = True
                highest_since_entry = close_vals[i]

    return entries, exits