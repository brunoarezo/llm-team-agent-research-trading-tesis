import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 40, "int"),
    "mult_rango": (1.0, 3.0, "float"),
    "p_cierre": (0.05, 0.5, "float"),
    "stop_atr": (0.3, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_rango, mult_rango, p_cierre, stop_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    rango_ma = rango.rolling(window=n_rango, min_periods=n_rango).mean()
    expansion_ratio = rango / rango_ma.replace(0, np.nan)

    denom = (high - low).replace(0, np.nan)
    close_pos = (close - low) / denom

    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        session_date = pd.Series(idx.date, index=idx)
    else:
        session_date = pd.Series(idx, index=idx)
    prev_date = session_date.shift(1)
    is_first_bar = (session_date != prev_date) | prev_date.isna()

    out = pd.DataFrame(
        {
            "rango": rango,
            "rango_ma": rango_ma,
            "expansion_ratio": expansion_ratio,
            "close_pos": close_pos,
            "is_first_bar": is_first_bar.astype(bool),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rango, mult_rango, p_cierre, stop_atr, hold_max):
    ind = indicators(df, n_rango, mult_rango, p_cierre, stop_atr, hold_max)

    expansion = ind["expansion_ratio"] > mult_rango
    cierre_bajo = ind["close_pos"] < p_cierre
    not_first = ~ind["is_first_bar"]

    signal_condition = (expansion & cierre_bajo & not_first).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = df["close"].to_numpy()
    high_arr = df["high"].to_numpy()
    low_arr = df["low"].to_numpy()
    rango_arr = ind["rango"].to_numpy()
    cond_arr = signal_condition.to_numpy()

    in_position = False
    entry_high = np.nan
    entry_low = np.nan
    entry_range = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            if close_arr[i] > entry_high:
                exit_now = True
            elif close_arr[i] < (entry_low - stop_atr * entry_range):
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_high = np.nan
                entry_low = np.nan
                entry_range = np.nan
                bars_held = 0
        else:
            if cond_arr[i] and not np.isnan(rango_arr[i]):
                entries[i] = True
                in_position = True
                entry_high = high_arr[i]
                entry_low = low_arr[i]
                entry_range = rango_arr[i]
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s