import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (5, 30, "int"),
    "intraday_lb": (4, 20, "int"),
    "drop_k": (1.0, 4.0, "float"),
    "exit_atr": (0.5, 3.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, atr_window, intraday_lb, drop_k, exit_atr, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    session = _session_id(df.index)

    tr = (high - low)
    atr = tr.shift(1).rolling(window=atr_window, min_periods=atr_window).mean()

    session_open = close.groupby(session).transform(lambda s: s.shift(1).iloc[0] if len(s) > 1 else np.nan)
    first_close = close.groupby(session).cumcount() == 0
    session_open_close = close.where(first_close)
    session_open_close = session_open_close.groupby(session).ffill()

    bar_count = close.groupby(session).cumcount()
    bars_in_session_so_far = bar_count + 1

    rolling_min_close = (
        close.groupby(session)
        .apply(lambda s: s.shift(1).rolling(window=intraday_lb, min_periods=intraday_lb).min())
        .reset_index(level=0, drop=True)
    )

    drawdown = (close - session_open_close) / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["session_open_close"] = session_open_close
    out["rolling_min_close"] = rolling_min_close
    out["drawdown_atr"] = drawdown
    out["bars_in_session_so_far"] = bars_in_session_so_far
    return out


def generate_signals(df, atr_window, intraday_lb, drop_k, exit_atr, stop_atr):
    close = df["close"]
    session = _session_id(df.index)

    ind = indicators(df, atr_window, intraday_lb, drop_k, exit_atr, stop_atr)
    atr = ind["atr"]
    rolling_min_close = ind["rolling_min_close"]
    drawdown = ind["drawdown_atr"]

    bars_per_session = session.groupby(session).transform("count")
    bar_pos = session.groupby(session).cumcount()
    bars_remaining = bars_per_session - bar_pos - 1

    is_last_hour = (bars_remaining >= 1) & (bars_remaining <= 4)

    new_intraday_low = close < rolling_min_close

    deep_drawdown = drawdown <= -drop_k

    raw_entry = (
        is_last_hour
        & new_intraday_low.fillna(False)
        & deep_drawdown.fillna(False)
        & atr.notna()
    )

    is_first_bar_of_session = bar_pos == 0

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    close_vals = close.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values
    first_bar_vals = is_first_bar_of_session.values

    for i in range(n):
        if in_position:
            c = close_vals[i]
            target = entry_price + exit_atr * entry_atr
            stop = entry_price - stop_atr * entry_atr
            hit_target = c > target
            hit_stop = c < stop
            new_session_first_bar = first_bar_vals[i] and i > entry_i

            if hit_stop:
                exits.iloc[i] = True
                in_position = False
            elif hit_target:
                exits.iloc[i] = True
                in_position = False
            elif new_session_first_bar:
                exits.iloc[i] = True
                in_position = False
        else:
            if raw_entry_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                entry_i = i

    return entries, exits