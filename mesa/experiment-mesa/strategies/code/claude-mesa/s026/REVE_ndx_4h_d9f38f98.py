import pandas as pd
import numpy as np

PARAM_SPACE = {
    "look": (10, 40, "int"),
    "drop_min": (1.0, 3.5, "float"),
    "hold": (2, 9, "int"),
    "stop_atr": (1.0, 3.0, "float"),
}


def indicators(df, look, drop_min, hold, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    close_min_window = close.rolling(look, min_periods=look).min()
    is_new_min = (close == close_min_window).astype(float)

    rolling_max_7 = close.rolling(7, min_periods=7).max()
    drop = (rolling_max_7 - close) / atr14

    sma10 = close.rolling(10, min_periods=10).mean()

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["close_min_window"] = close_min_window
    out["is_new_min"] = is_new_min
    out["rolling_max_7"] = rolling_max_7
    out["drop"] = drop
    out["sma10"] = sma10
    return out


def generate_signals(df, look, drop_min, hold, stop_atr):
    ind = indicators(df, look, drop_min, hold, stop_atr)
    atr = ind["atr14"]
    is_new_min = ind["is_new_min"]
    drop = ind["drop"]
    sma10 = ind["sma10"]

    close = df["close"]
    open_ = df["open"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    allowed_entry_hours = (12, 16, 20)

    in_position = False
    entry_price = None
    frozen_atr = None
    entry_bar_idx = None
    exit_pending = False

    for i in range(1, n):
        t = i - 1
        was_in_position = in_position

        if was_in_position:
            if exit_pending:
                hour_i = df.index[i].hour
                if hour_i != 0:
                    exits.iloc[i] = True
                    in_position = False
                    exit_pending = False
            else:
                if (
                    entry_bar_idx is not None
                    and t >= entry_bar_idx
                    and not np.isnan(sma10.iloc[t])
                    and not np.isnan(close.iloc[t])
                ):
                    bars_since_entry = t - entry_bar_idx
                    cond_a = close.iloc[t] >= sma10.iloc[t]
                    cond_b = (
                        frozen_atr is not None
                        and not np.isnan(frozen_atr)
                        and close.iloc[t] < (entry_price - stop_atr * frozen_atr)
                    )
                    cond_c = bars_since_entry >= hold
                    if cond_a or cond_b or cond_c:
                        hour_i = df.index[i].hour
                        if hour_i != 0:
                            exits.iloc[i] = True
                            in_position = False
                        else:
                            exit_pending = True

        if not was_in_position and not in_position:
            if (
                not np.isnan(is_new_min.iloc[t])
                and not np.isnan(drop.iloc[t])
                and is_new_min.iloc[t] == 1.0
                and drop.iloc[t] >= drop_min
            ):
                hour_i = df.index[i].hour
                if hour_i in allowed_entry_hours:
                    entries.iloc[i] = True
                    in_position = True
                    entry_price = open_.iloc[i]
                    frozen_atr = atr.iloc[t]
                    entry_bar_idx = i
                    exit_pending = False

    return entries, exits