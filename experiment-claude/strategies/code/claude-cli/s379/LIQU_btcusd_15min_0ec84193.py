import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_bars": (10, 60, "int"),
    "drop_mult": (0.8, 3.5, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "take_mult": (0.5, 3.0, "float"),
    "hold_max": (4, 60, "int"),
}


def indicators(df, atr_bars, drop_mult, vol_mult, take_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_bars, min_periods=atr_bars).mean()
    atr_rel = atr / close.shift(1)

    bar_return = close / open_ - 1.0

    vol_avg = volume.rolling(atr_bars, min_periods=atr_bars).mean()
    vol_ratio = volume / vol_avg

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_rel"] = atr_rel
    out["bar_return"] = bar_return
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    return out


def generate_signals(df, atr_bars, drop_mult, vol_mult, take_mult, hold_max):
    ind = indicators(df, atr_bars, drop_mult, vol_mult, take_mult, hold_max)

    atr_rel = ind["atr_rel"]
    bar_return = ind["bar_return"]
    vol_ratio = ind["vol_ratio"]
    close_pos = ind["close_pos"]
    atr = ind["atr"]

    valid = atr_rel.notna() & vol_ratio.notna() & close_pos.notna()

    capitulation = (
        valid
        & (bar_return < -drop_mult * atr_rel)
        & (vol_ratio > vol_mult)
        & (close_pos < (1.0 / 3.0))
    )

    close = df["close"]
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    stop_mult = 2.0 * take_mult

    in_position = False
    entry_price = None
    entry_atr = None
    bars_in_trade = 0
    cap_vals = capitulation.values
    close_vals = close.values
    atr_vals = atr.values

    for i in range(n):
        if not in_position:
            if cap_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            price = close_vals[i]
            take_level = entry_price + take_mult * entry_atr
            stop_level = entry_price - stop_mult * entry_atr

            should_exit = False
            if price >= take_level:
                should_exit = True
            elif price <= stop_level:
                should_exit = True
            elif bars_in_trade >= hold_max:
                should_exit = True

            if should_exit:
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                entry_atr = None
                bars_in_trade = 0

    return entries, exits