import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_period": (5, 20, "int"),
    "atr_period": (10, 30, "int"),
    "vol_period": (50, 150, "int"),
    "mom_mult": (0.5, 3.0, "float"),
    "vol_ratio_min": (0.8, 2.0, "float"),
}


def indicators(df, mom_period, atr_period, vol_period, mom_mult, vol_ratio_min):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    mom = (close / close.shift(mom_period)) - 1.0

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_n = atr / close

    vol_median = volume.rolling(vol_period, min_periods=vol_period).median()
    vol_rel = volume / vol_median

    threshold = mom_mult * atr_n

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["atr_n"] = atr_n
    out["vol_rel"] = vol_rel
    out["threshold"] = threshold
    out["vol_ratio_min"] = vol_ratio_min
    return out


def generate_signals(df, mom_period, atr_period, vol_period, mom_mult, vol_ratio_min):
    ind = indicators(df, mom_period, atr_period, vol_period, mom_mult, vol_ratio_min)

    mom = ind["mom"]
    threshold = ind["threshold"]
    vol_rel = ind["vol_rel"]

    valid = mom.notna() & threshold.notna() & vol_rel.notna()

    raw_entry = valid & (mom > threshold) & (vol_rel > vol_ratio_min)

    hold_bars = 8

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    raw_entry_vals = raw_entry.values
    mom_vals = mom.values
    n = len(df)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = False
            if not np.isnan(mom_vals[i]) and mom_vals[i] < 0:
                exit_now = True
            elif bars_in_trade >= hold_bars:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
            else:
                if raw_entry_vals[i]:
                    entries.iloc[i] = False
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits