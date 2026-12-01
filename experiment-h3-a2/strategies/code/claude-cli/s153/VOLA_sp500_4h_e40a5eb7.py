import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "band_mult": (1.0, 3.5, "float"),
    "regime_n": (50, 250, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, ma_n, band_mult, regime_n, hold_max):
    close = df["close"]

    ma = close.rolling(ma_n).mean()
    ret = close.pct_change()
    std = ret.rolling(ma_n).std()
    lower_band = ma - band_mult * std * close

    regime_ma = close.rolling(regime_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ret_std"] = std
    out["lower_band"] = lower_band
    out["regime_ma"] = regime_ma
    out["dist_to_lower"] = close - lower_band
    out["dist_to_regime"] = close - regime_ma
    return out


def generate_signals(df, ma_n, band_mult, regime_n, hold_max):
    close = df["close"]
    ind = indicators(df, ma_n, band_mult, regime_n, hold_max)

    ma = ind["ma"]
    lower_band = ind["lower_band"]
    regime_ma = ind["regime_ma"]

    oversold = close < lower_band
    in_uptrend = close > regime_ma

    raw_entry = (oversold & in_uptrend).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    ma_vals = ma.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            ma_i = ma_vals[i]
            price_above_ma = (not np.isnan(ma_i)) and close_vals[i] > ma_i
            if price_above_ma or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits