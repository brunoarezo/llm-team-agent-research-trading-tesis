import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (100, 300, "int"),
    "ma_short": (10, 50, "int"),
    "k_band": (0.5, 3.0, "float"),
    "vol_window": (10, 50, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, ma_long, ma_short, k_band, vol_window, hold_max):
    close = df["close"]

    sma_long = close.rolling(ma_long, min_periods=ma_long).mean()
    sma_short = close.rolling(ma_short, min_periods=ma_short).mean()

    returns = close.pct_change()
    vol = returns.rolling(vol_window, min_periods=vol_window).std()
    scaled_std = vol * close

    lower_band = sma_short - k_band * scaled_std

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_short"] = sma_short
    out["returns"] = returns
    out["vol"] = vol
    out["scaled_std"] = scaled_std
    out["lower_band"] = lower_band
    out["above_long"] = (close > sma_long).astype(float)
    out["below_lower_band"] = (close < lower_band).astype(float)

    return out


def generate_signals(df, ma_long, ma_short, k_band, vol_window, hold_max):
    close = df["close"]
    ind = indicators(df, ma_long, ma_short, k_band, vol_window, hold_max)

    sma_long = ind["sma_long"]
    sma_short = ind["sma_short"]
    lower_band = ind["lower_band"]

    valid = sma_long.notna() & sma_short.notna() & lower_band.notna()

    raw_entry = (close > sma_long) & (close < lower_band) & valid
    exit_meanrevert = (close > sma_short) & sma_short.notna()
    exit_trendbreak = (close < sma_long) & sma_long.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    idx = df.index
    raw_entry_arr = raw_entry.to_numpy()
    exit_mr_arr = exit_meanrevert.to_numpy()
    exit_tb_arr = exit_trendbreak.to_numpy()

    entries_arr = np.zeros(len(idx), dtype=bool)
    exits_arr = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not in_position:
            if raw_entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_mr_arr[i] or exit_tb_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits