import pandas as pd
import numpy as np

PARAM_SPACE = {
    "session_lookback": (30, 120, "int"),
    "entry_threshold_std": (0.6, 2.0, "float"),
    "exit_bars": (3, 12, "int"),
    "exit_threshold_std": (0.3, 1.5, "float"),
    "bar_std_lookback": (30, 120, "int"),
}

TOKYO_START_HOUR = 0
TOKYO_END_HOUR = 8  # apertura de Londres / cierre de la sesión de Tokio


def indicators(df, session_lookback, entry_threshold_std, exit_bars, exit_threshold_std, bar_std_lookback):
    hour = df.index.hour
    date = df.index.normalize()

    is_tokyo_open_bar = pd.Series(hour == TOKYO_START_HOUR, index=df.index)
    is_tokyo_close_bar = pd.Series(hour == (TOKYO_END_HOUR - 1), index=df.index)
    is_london_open_bar = pd.Series(hour == TOKYO_END_HOUR, index=df.index)

    tokyo_open_price = df["open"].where(is_tokyo_open_bar)
    tokyo_close_price = df["close"].where(is_tokyo_close_bar)

    # ffill dentro de cada dia: solo propaga valores ya conocidos, sin usar el futuro
    tokyo_open_ff = tokyo_open_price.groupby(date).ffill()
    tokyo_close_ff = tokyo_close_price.groupby(date).ffill()

    session_return = tokyo_close_ff / tokyo_open_ff - 1.0

    session_return_at_entry = session_return.where(is_london_open_bar)
    daily_session_returns = session_return_at_entry.dropna()
    daily_session_std = daily_session_returns.rolling(
        session_lookback, min_periods=session_lookback
    ).std()

    session_std = daily_session_std.reindex(df.index).ffill()
    entry_threshold_line = -entry_threshold_std * session_std

    bar_returns = df["close"].pct_change()
    bar_std = bar_returns.rolling(bar_std_lookback, min_periods=bar_std_lookback).std()
    exit_threshold_line = exit_threshold_std * bar_std

    out = pd.DataFrame(
        {
            "session_return": session_return,
            "session_std": session_std,
            "entry_threshold_line": entry_threshold_line,
            "bar_std": bar_std,
            "exit_threshold_line": exit_threshold_line,
        },
        index=df.index,
    )
    return out


def generate_signals(df, session_lookback, entry_threshold_std, exit_bars, exit_threshold_std, bar_std_lookback):
    ind = indicators(
        df,
        session_lookback,
        entry_threshold_std,
        exit_bars,
        exit_threshold_std,
        bar_std_lookback,
    )

    hour = df.index.hour
    is_london_open_bar = pd.Series(hour == TOKYO_END_HOUR, index=df.index)

    entries_signal = (
        (ind["session_return"] < ind["entry_threshold_line"])
        & is_london_open_bar
        & ind["session_std"].notna()
    )
    entries_signal = entries_signal.fillna(False)

    close = df["close"].to_numpy()
    entries_arr = entries_signal.to_numpy()
    exit_threshold_arr = ind["exit_threshold_line"].to_numpy()

    n = len(df)
    actual_entries = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            cum_return = close[i] / entry_price - 1.0
            threshold = exit_threshold_arr[i]
            hit_threshold = (not np.isnan(threshold)) and (cum_return > threshold)
            if bars_held >= exit_bars or hit_threshold:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close[i]
            bars_held = 0
            actual_entries[i] = True

    entries = pd.Series(actual_entries, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits