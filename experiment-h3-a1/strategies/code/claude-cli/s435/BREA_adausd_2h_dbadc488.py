import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 80, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "atr_n": (7, 50, "int"),
    "trail_atr": (1.0, 5.0, "float"),
    "max_hold": (10, 100, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, donchian_n, vol_mult, atr_n, trail_atr, max_hold):
    donchian_high = df["high"].rolling(donchian_n).max().shift(1)

    vol_ma = df["volume"].rolling(50).mean()
    vol_ratio = df["volume"] / vol_ma

    tr = _true_range(df)
    atr = tr.rolling(atr_n).mean()
    atr_median_200 = atr.rolling(200).median()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    out["atr_median_200"] = atr_median_200
    return out


def generate_signals(df, donchian_n, vol_mult, atr_n, trail_atr, max_hold):
    ind = indicators(df, donchian_n, vol_mult, atr_n, trail_atr, max_hold)

    donchian_high = ind["donchian_high"]
    vol_ratio = ind["vol_ratio"]
    atr = ind["atr"]
    atr_median_200 = ind["atr_median_200"]

    close = df["close"]

    breakout_cond = close > donchian_high
    volume_cond = vol_ratio > vol_mult
    fuel_cond = atr > atr_median_200

    raw_entry = breakout_cond & volume_cond & fuel_cond
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    in_position = False
    bars_held = 0
    highest_close_since_entry = -np.inf

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_vals[i] > highest_close_since_entry:
                highest_close_since_entry = close_vals[i]

            cur_atr = atr_vals[i]
            trail_stop_hit = False
            if not np.isnan(cur_atr):
                trail_level = highest_close_since_entry - trail_atr * cur_atr
                if close_vals[i] < trail_level:
                    trail_stop_hit = True

            time_stop_hit = bars_held >= max_hold

            if trail_stop_hit or time_stop_hit:
                exits[i] = True
                in_position = False
                bars_held = 0
                highest_close_since_entry = -np.inf
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
                highest_close_since_entry = close_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s