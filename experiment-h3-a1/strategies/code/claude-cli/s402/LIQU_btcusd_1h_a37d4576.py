import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_window": (24, 200, "int"),
    "act_pct": (0.10, 0.40, "float"),
    "ma_window": (8, 60, "int"),
    "max_hold": (2, 30, "int"),
}


def indicators(df, act_window, act_pct, ma_window, max_hold):
    volume = df["volume"]
    close = df["close"]
    low = df["low"]

    ret = close.pct_change()
    ma = close.rolling(window=ma_window, min_periods=ma_window).mean()

    act_threshold = volume.rolling(window=act_window, min_periods=act_window).quantile(act_pct)

    discount = (close - ma) / ma
    vol_gap = (volume - act_threshold) / act_threshold.replace(0, np.nan)
    close_vs_low = (close - low) / low.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["return"] = ret
    out["ma"] = ma
    out["volume"] = volume
    out["act_threshold"] = act_threshold
    out["discount"] = discount
    out["vol_gap"] = vol_gap
    out["close_vs_low"] = close_vs_low
    return out


def generate_signals(df, act_window, act_pct, ma_window, max_hold):
    ind = indicators(df, act_window, act_pct, ma_window, max_hold)

    close = df["close"]
    low = df["low"]
    volume = df["volume"]
    ma = ind["ma"]
    ret = ind["return"]
    act_threshold = ind["act_threshold"]

    low_liquidity = volume < act_threshold
    negative_return = ret < 0
    below_ma = close < ma
    not_at_low = close > low

    entries = (
        low_liquidity
        & negative_return
        & below_ma
        & not_at_low
        & act_threshold.notna()
        & ma.notna()
        & ret.notna()
    )
    entries = entries.fillna(False)

    back_above_ma = close > ma
    exits_ma = back_above_ma.fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0
    entry_positions = np.where(entries.values)[0]
    entry_set = set(entry_positions.tolist())

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exits_ma.iloc[i] or bars_held >= max_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        if not in_position and i in entry_set:
            in_position = True
            bars_held = 0

    return entries, exits