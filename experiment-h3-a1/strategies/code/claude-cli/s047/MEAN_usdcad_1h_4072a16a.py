import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "hold_bars": (3, 24, "int"),
}


def indicators(df, n_ma, k_sigma, hold_bars):
    close = df["close"]

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()
    returns = close.pct_change()
    ret_std = returns.rolling(window=n_ma, min_periods=n_ma).std()

    deviation = close - ma
    zscore = deviation / (ma * ret_std)

    hour_utc = df.index.hour
    in_fixing_window = pd.Series(
        (hour_utc >= 15) & (hour_utc <= 17), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ret_std"] = ret_std
    out["deviation"] = deviation
    out["zscore"] = zscore
    out["in_fixing_window"] = in_fixing_window
    out["lower_band"] = ma - k_sigma * ret_std * ma
    return out


def generate_signals(df, n_ma, k_sigma, hold_bars):
    ind = indicators(df, n_ma, k_sigma, hold_bars)

    close = df["close"]
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    in_fixing_window = ind["in_fixing_window"]

    valid = ma.notna() & lower_band.notna()

    raw_trigger = valid & in_fixing_window & (close < lower_band)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if i > 0 and raw_trigger.iloc[i - 1] and not in_position:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            continue

        if in_position:
            bars_in_trade += 1
            cross_above = (
                pd.notna(ma.iloc[i])
                and close.iloc[i] > ma.iloc[i]
            )
            if cross_above or bars_in_trade >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits