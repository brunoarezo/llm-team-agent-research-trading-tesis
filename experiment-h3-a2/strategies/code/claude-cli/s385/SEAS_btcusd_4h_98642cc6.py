import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (10, 80, "int"),
    "vol_len": (5, 40, "int"),
    "vol_pctl": (0.4, 0.9, "float"),
    "stop_atr": (1.0, 5.0, "float"),
    "atr_len": (5, 30, "int"),
}


def indicators(df, trend_len, vol_len, vol_pctl, stop_atr, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(trend_len, min_periods=trend_len).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_len, min_periods=vol_len).std()
    vol_threshold = realized_vol.rolling(500, min_periods=vol_len).quantile(vol_pctl)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    weekday = df.index.weekday
    is_friday = pd.Series(weekday == 4, index=df.index)
    is_monday = pd.Series(weekday == 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["realized_vol"] = realized_vol
    out["vol_threshold"] = vol_threshold
    out["atr"] = atr
    out["is_friday"] = is_friday.astype(float)
    out["is_monday"] = is_monday.astype(float)
    return out


def generate_signals(df, trend_len, vol_len, vol_pctl, stop_atr, atr_len):
    close = df["close"]
    ind = indicators(df, trend_len, vol_len, vol_pctl, stop_atr, atr_len)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    weekday = df.index.weekday
    is_friday = weekday == 4
    is_monday = weekday == 0

    # Last bar of each friday: friday bar whose next bar is not friday (or end of data)
    next_weekday = np.roll(weekday, -1)
    is_last_friday_bar = is_friday & (next_weekday != 4)
    is_last_friday_bar[-1] = is_friday[-1]  # last bar in dataset edge case

    # First bar of each monday: monday bar whose previous bar is not monday
    prev_weekday = np.roll(weekday, 1)
    is_first_monday_bar = is_monday & (prev_weekday != 0)
    is_first_monday_bar[0] = is_monday[0]

    trend_ok = (close > ind["sma"]).to_numpy()
    vol_ok = (ind["realized_vol"] < ind["vol_threshold"]).to_numpy()
    valid = (~ind["sma"].isna()) & (~ind["realized_vol"].isna()) & (~ind["vol_threshold"].isna()) & (~ind["atr"].isna())
    valid = valid.to_numpy()

    entry_cond = is_last_friday_bar & trend_ok & vol_ok & valid

    atr_vals = ind["atr"].to_numpy()
    close_vals = close.to_numpy()

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            # emergency stop check
            if close_vals[i] < entry_price - stop_atr * entry_atr:
                exits.iloc[i] = True
                in_position = False
                continue
            # normal exit: first monday bar after entry
            if is_first_monday_bar[i]:
                exits.iloc[i] = True
                in_position = False
                continue
        else:
            if entry_cond[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]

    return entries, exits