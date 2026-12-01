import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_pct": (0.1, 2.0, "float"),
    "hold_bars": (2, 24, "int"),
    "target_pct": (0.4, 2.5, "float"),
}


def indicators(df, drop_pct, hold_bars, target_pct):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    broker_hour = df.index.hour

    bar_range = (high - low).replace(0, np.nan)
    pos_in_range = (close - low) / bar_range
    pos_in_range = pos_in_range.fillna(0.0)

    bar_ret_pct = (close / open_ - 1.0) * 100.0

    is_window_bar = pd.Series(broker_hour == 18, index=df.index)
    is_maintenance_bar = pd.Series(broker_hour == 0, index=df.index)

    out = pd.DataFrame(
        {
            "broker_hour": broker_hour,
            "bar_ret_pct": bar_ret_pct,
            "pos_in_range": pos_in_range,
            "is_window_bar": is_window_bar,
            "is_maintenance_bar": is_maintenance_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_pct, hold_bars, target_pct):
    open_ = df["open"].values
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    broker_hour = df.index.hour.values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hold_bars_eff = int(min(hold_bars, 24))

    in_position = False
    entry_price = 0.0
    entry_idx = -1

    for i in range(n):
        hour = broker_hour[i]

        if in_position:
            bars_held = i - entry_idx
            if hour != 0:
                cond_target = close[i] >= entry_price * (1.0 + target_pct / 100.0)
                cond_time = bars_held >= hold_bars_eff
                if cond_target or cond_time:
                    exits[i] = True
                    in_position = False
                    continue

        if (not in_position) and hour == 18:
            rng = high[i] - low[i]
            threshold = low[i] + 0.25 * rng
            ret = close[i] / open_[i] - 1.0
            absorbed = close[i] > threshold
            if ret <= -drop_pct / 100.0 and absorbed:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits