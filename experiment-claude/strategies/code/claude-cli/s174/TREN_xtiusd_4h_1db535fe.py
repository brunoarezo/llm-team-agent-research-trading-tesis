import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_n": (8, 60, "int"),
    "sig_in": (0.5, 3.0, "float"),
    "sig_out": (-1.0, 1.0, "float"),
    "max_hold": (6, 80, "int"),
    "h_ini": (7, 13, "int"),
}


def _session_window(index, h_ini):
    h_fin = (h_ini + 6) % 24
    hours = index.hour
    if h_ini < h_fin:
        return (hours >= h_ini) & (hours < h_fin)
    return (hours >= h_ini) | (hours < h_fin)


def indicators(df, lookback_n, sig_in, sig_out, max_hold, h_ini):
    close = df["close"]
    log_close = np.log(close)

    cum_ret = log_close - log_close.shift(lookback_n)

    ret_1 = log_close.diff()
    realized_vol = ret_1.rolling(window=lookback_n, min_periods=lookback_n).std()

    denom = realized_vol * np.sqrt(lookback_n)
    denom = denom.replace(0.0, np.nan)

    signal = cum_ret / denom

    in_session = pd.Series(
        _session_window(df.index, h_ini), index=df.index
    )

    out = pd.DataFrame(
        {
            "cum_ret": cum_ret,
            "realized_vol": realized_vol,
            "signal": signal,
            "in_session": in_session.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback_n, sig_in, sig_out, max_hold, h_ini):
    ind = indicators(df, lookback_n, sig_in, sig_out, max_hold, h_ini)
    signal = ind["signal"]
    in_session = ind["in_session"] > 0.5

    valid = signal.notna()

    raw_entry = (signal > sig_in) & in_session & valid
    raw_exit_signal = (signal < sig_out) & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    raw_exit_arr = raw_exit_signal.to_numpy()

    position_open = False
    bars_held = 0

    for i in range(n):
        if not position_open:
            if raw_entry_arr[i]:
                entries[i] = True
                position_open = True
                bars_held = 0
        else:
            bars_held += 1
            if raw_exit_arr[i] or bars_held >= max_hold:
                exits[i] = True
                position_open = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits