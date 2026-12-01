import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "trend_n": (30, 150, "int"),
    "atr_n": (7, 30, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, donchian_n, trend_n, atr_n, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_n, adjust=False, min_periods=atr_n).mean()

    donchian_high = high.shift(1).rolling(donchian_n, min_periods=donchian_n).max()
    exit_n = max(2, donchian_n // 2)
    donchian_low_exit = low.shift(1).rolling(exit_n, min_periods=exit_n).min()

    trend_sma = close.rolling(trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["trend_sma"] = trend_sma
    out["atr_mult"] = atr_mult
    return out


def generate_signals(df, donchian_n, trend_n, atr_n, atr_mult):
    ind = indicators(df, donchian_n, trend_n, atr_n, atr_mult)
    close = df["close"]

    raw_entry = (close > ind["donchian_high"]) & (close > ind["trend_sma"])
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    highest_since_entry = np.nan

    close_vals = close.values
    donch_low_exit_vals = ind["donchian_low_exit"].values
    atr_vals = ind["atr"].values
    raw_entry_vals = raw_entry.values

    for i in range(len(df)):
        c = close_vals[i]

        if in_position:
            if c > highest_since_entry or np.isnan(highest_since_entry):
                highest_since_entry = c

            atr_i = atr_vals[i]
            trailing_stop = (
                highest_since_entry - atr_mult * atr_i
                if not np.isnan(atr_i)
                else np.nan
            )
            donch_exit = donch_low_exit_vals[i]

            stop_hit = (not np.isnan(trailing_stop)) and (c < trailing_stop)
            range_exit = (not np.isnan(donch_exit)) and (c < donch_exit)

            if stop_hit or range_exit:
                exits.iloc[i] = True
                in_position = False
                highest_since_entry = np.nan
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                highest_since_entry = c

    return entries, exits