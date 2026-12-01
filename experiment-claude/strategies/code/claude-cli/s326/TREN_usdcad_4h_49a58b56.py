import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (100, 300, "int"),
    "ma_short": (10, 40, "int"),
    "k": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_long, ma_short, k, hold_max):
    close = df["close"]

    ma_long_s = close.rolling(ma_long).mean()
    ma_short_s = close.rolling(ma_short).mean()
    std_short = close.rolling(ma_short).std()
    lower_band = ma_short_s - k * std_short

    regime_up = close > ma_long_s

    out = pd.DataFrame(index=df.index)
    out["ma_long"] = ma_long_s
    out["ma_short"] = ma_short_s
    out["std_short"] = std_short
    out["lower_band"] = lower_band
    out["regime_up"] = regime_up.astype(float)

    return out


def generate_signals(df, ma_long, ma_short, k, hold_max):
    close = df["close"]

    ind = indicators(df, ma_long, ma_short, k, hold_max)
    ma_short_s = ind["ma_short"]
    lower_band = ind["lower_band"]
    regime_up = ind["regime_up"] > 0.5

    raw_entry = regime_up & (close < lower_band)
    back_above_short = close > ma_short_s

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not raw_entry.iloc[i] and not back_above_short.iloc[i] and not in_position:
            continue

        if in_position:
            bars_in_trade += 1
            exit_now = bool(back_above_short.iloc[i]) or (bars_in_trade >= hold_max)
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits