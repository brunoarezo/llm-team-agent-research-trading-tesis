import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_thr": (0.1, 1.5, "float"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_period": (5, 40, "int"),
}


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, gap_thr, hold_bars, stop_atr, atr_period):
    atr = _atr(df, atr_period)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_monday = dow == 0
    prev_is_monday = is_monday.shift(1).fillna(False).astype(bool)
    is_first_monday_bar = is_monday & (~prev_is_monday)

    is_friday = dow == 4
    friday_close = df["close"].where(is_friday).ffill()

    gap = friday_close - df["close"]
    atr_safe = atr.replace(0.0, np.nan)
    gap_in_atr = gap / atr_safe

    trigger = is_first_monday_bar & (gap_in_atr >= gap_thr)

    out = pd.DataFrame(
        {
            "atr": atr,
            "friday_close": friday_close,
            "gap": gap,
            "gap_in_atr": gap_in_atr,
            "is_first_monday_bar": is_first_monday_bar.astype(float),
            "trigger": trigger.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_thr, hold_bars, stop_atr, atr_period):
    ind = indicators(df, gap_thr, hold_bars, stop_atr, atr_period)

    trigger = ind["trigger"].astype(bool)
    entries_raw = trigger.shift(1).fillna(False).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    friday_close_vals = ind["friday_close"].to_numpy()
    entries_raw_vals = entries_raw.to_numpy()

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_friday_close = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            price = close[i]
            stop_level = entry_price - stop_atr * entry_atr
            time_exit = bars_since_entry >= hold_bars
            recovery_exit = price >= entry_friday_close
            stop_exit = price <= stop_level

            if time_exit or recovery_exit or stop_exit:
                exits.iat[i] = True
                in_position = False
        else:
            if (
                entries_raw_vals[i]
                and not np.isnan(atr_vals[i])
                and not np.isnan(friday_close_vals[i])
            ):
                entries.iat[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr_vals[i]
                entry_friday_close = friday_close_vals[i]
                bars_since_entry = 0

    return entries, exits