import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_fijacion": (10, 20, "int"),
    "disloc_k": (0.3, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 12, "int"),
    "exit_atr": (0.5, 4.0, "float"),
}


def indicators(df, hora_fijacion, disloc_k, atr_n, hold_bars, exit_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_pct = atr / close.replace(0, np.nan)

    bar_return = close / open_.replace(0, np.nan) - 1.0

    is_fix_hour = (df.index.hour == hora_fijacion).astype(int)

    dislocation_ratio = bar_return / atr_pct.replace(0, np.nan)

    entry_threshold = -disloc_k * atr_pct

    out = pd.DataFrame(
        {
            "bar_return": bar_return,
            "atr": atr,
            "atr_pct": atr_pct,
            "is_fix_hour": is_fix_hour,
            "dislocation_ratio": dislocation_ratio,
            "entry_threshold": entry_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_fijacion, disloc_k, atr_n, hold_bars, exit_atr):
    ind = indicators(df, hora_fijacion, disloc_k, atr_n, hold_bars, exit_atr)

    is_fix_hour = ind["is_fix_hour"].astype(bool)
    bar_return = ind["bar_return"]
    atr_pct = ind["atr_pct"]

    raw_signal = (
        is_fix_hour
        & atr_pct.notna()
        & bar_return.notna()
        & (bar_return < -disloc_k * atr_pct)
    ).values

    close_vals = df["close"].values
    atr_pct_vals = atr_pct.values

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr_pct = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_signal[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr_pct = atr_pct_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            if entry_price != 0 and not np.isnan(entry_price) and not np.isnan(entry_atr_pct) and entry_atr_pct > 0:
                ret_since_entry = close_vals[i] / entry_price - 1.0
                stop_hit = ret_since_entry < -exit_atr * entry_atr_pct
                take_hit = ret_since_entry > exit_atr * entry_atr_pct
            else:
                stop_hit = False
                take_hit = False
            time_hit = bars_held >= hold_bars

            if stop_hit or take_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr_pct = np.nan
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits