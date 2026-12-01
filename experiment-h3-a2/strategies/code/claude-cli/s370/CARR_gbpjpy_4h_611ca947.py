import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (80, 300, "int"),
    "slope_lag": (10, 60, "int"),
    "don_window": (40, 150, "int"),
    "band_pct": (0.15, 0.45, "float"),
    "max_hold": (20, 120, "int"),
}


def indicators(df, ma_long, slope_lag, don_window, band_pct, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_long = close.rolling(ma_long).mean()
    sma_long_lagged = sma_long.shift(slope_lag)
    structure_up = sma_long - sma_long_lagged

    don_high = high.rolling(don_window).max()
    don_low = low.rolling(don_window).min()
    don_range = don_high - don_low
    don_mid = (don_high + don_low) / 2.0

    band_threshold = don_low + band_pct * don_range

    close_prev = close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_long_lagged"] = sma_long_lagged
    out["structure_up"] = structure_up
    out["don_high"] = don_high
    out["don_low"] = don_low
    out["don_mid"] = don_mid
    out["band_threshold"] = band_threshold
    out["close_prev"] = close_prev

    return out


def generate_signals(df, ma_long, slope_lag, don_window, band_pct, max_hold):
    close = df["close"]
    ind = indicators(df, ma_long, slope_lag, don_window, band_pct, max_hold)

    financing_alive = ind["structure_up"] > 0
    in_lower_band = (close <= ind["band_threshold"]) & (close > ind["don_low"])
    confirms_turn = close > ind["close_prev"]

    valid = (
        ind["sma_long"].notna()
        & ind["sma_long_lagged"].notna()
        & ind["don_high"].notna()
        & ind["don_low"].notna()
        & ind["close_prev"].notna()
    )

    entries = financing_alive & in_lower_band & confirms_turn & valid
    entries = entries.fillna(False)

    back_above_mid = close > ind["don_mid"]
    structure_break = close < ind["don_low"]

    exits_signal = (back_above_mid | structure_break) & valid
    exits_signal = exits_signal.fillna(False)

    entries_arr = entries.to_numpy()
    exits_arr = exits_signal.to_numpy()
    n = len(df)
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exits_arr[i] or bars_in_position >= max_hold:
                final_exits[i] = True
                in_position = False
                bars_in_position = 0
        if not in_position and entries_arr[i]:
            if not (in_position):
                in_position = True
                bars_in_position = 0

    exits = pd.Series(final_exits, index=df.index)

    return entries, exits