import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dip_pct": (0.005, 0.05, "float"),
    "lookback_bars": (12, 96, "int"),
    "exit_hour": (0, 23, "int"),
    "max_hold_bars": (6, 48, "int"),
}


def indicators(df, dip_pct, lookback_bars, exit_hour, max_hold_bars):
    close = df["close"]

    sma = close.rolling(window=lookback_bars, min_periods=lookback_bars).mean()
    dip_threshold = sma * (1.0 - dip_pct)
    rolling_min6 = close.rolling(window=6, min_periods=6).min()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    is_weekend = ((dow == 5) | (dow == 6)).astype(float)
    is_monday = (dow == 0).astype(float)

    distance_to_sma = (close - sma) / sma

    out = pd.DataFrame(
        {
            "sma": sma,
            "dip_threshold": dip_threshold,
            "rolling_min6": rolling_min6,
            "distance_to_sma": distance_to_sma,
            "is_weekend": is_weekend,
            "is_monday": is_monday,
            "hour": hour.astype(float),
            "dow": dow.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, dip_pct, lookback_bars, exit_hour, max_hold_bars):
    ind = indicators(df, dip_pct, lookback_bars, exit_hour, max_hold_bars)

    close = df["close"]
    sma = ind["sma"]
    dip_threshold = ind["dip_threshold"]
    rolling_min6 = ind["rolling_min6"]
    dow = df.index.dayofweek
    hour = df.index.hour

    is_weekend = (dow == 5) | (dow == 6)
    dip_cond = close <= dip_threshold
    is_min6 = close <= rolling_min6
    valid_data = sma.notna() & rolling_min6.notna()

    entry_cond = (is_weekend & dip_cond & is_min6 & valid_data).to_numpy()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    sma_vals = sma.to_numpy()

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            cur_dow = dow[i]
            cur_hour = hour[i]

            monday_liquidity_back = (cur_dow == 0) and (cur_hour >= exit_hour)
            max_hold_exit = bars_held >= max_hold_bars

            sma_i = sma_vals[i]
            recovered_sma = (not np.isnan(sma_i)) and (close_vals[i] >= sma_i)

            if monday_liquidity_back or max_hold_exit or recovered_sma:
                exits.iat[i] = True
                in_position = False

    return entries, exits