import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "gap_z": (0.5, 3.0, "float"),
    "recup_frac": (0.2, 0.8, "float"),
    "trend_len": (10, 60, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, atr_len, gap_z, recup_frac, trend_len, stop_atr):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    session_date = pd.Series(df.index.date, index=df.index)
    is_first_bar = session_date.ne(session_date.shift(1))
    is_first_bar.iloc[0] = True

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
    atr_log = (atr / close.shift(1)).clip(lower=1e-9)

    prev_session_close = prev_close.where(is_first_bar).ffill()

    gap_log = np.log(open_ / prev_session_close)
    gap_norm = gap_log / atr_log

    bar_range = (high - low).replace(0, np.nan)
    recup = (close - low) / bar_range

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar
    out["atr"] = atr
    out["gap_norm"] = gap_norm
    out["recup"] = recup
    out["sma_trend"] = sma_trend
    out["prev_session_close"] = prev_session_close
    out["session_date"] = session_date
    return out


def generate_signals(df, atr_len, gap_z, recup_frac, trend_len, stop_atr):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    n = len(df)

    ind = indicators(df, atr_len, gap_z, recup_frac, trend_len, stop_atr)
    is_first_bar = ind["is_first_bar"]
    gap_norm = ind["gap_norm"]
    recup = ind["recup"]
    sma_trend = ind["sma_trend"]
    prev_session_close = ind["prev_session_close"]
    atr = ind["atr"]
    session_date = ind["session_date"]

    entry_cond = (
        is_first_bar
        & (gap_norm < -gap_z)
        & (recup > recup_frac)
        & (close > sma_trend)
        & gap_norm.notna()
        & sma_trend.notna()
        & recup.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_low = None
    entry_idx_date = None

    close_arr = close.values
    low_arr = low.values
    high_arr = high.values
    atr_arr = atr.values
    prev_sess_close_arr = prev_session_close.values
    session_date_arr = session_date.values
    entry_cond_arr = entry_cond.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_low = low_arr[i]
                entry_idx_date = session_date_arr[i]
        else:
            same_session = session_date_arr[i] == entry_idx_date
            is_last_bar_of_session = (
                i == n - 1 or session_date_arr[i] != session_date_arr[i + 1]
            )

            gap_closed = close_arr[i] > prev_sess_close_arr[i]

            stop_level = entry_low - stop_atr * atr_arr[i]
            stop_hit = (
                not np.isnan(stop_level) and close_arr[i] < stop_level
            )

            exit_now = False
            if same_session and is_last_bar_of_session:
                exit_now = True
            elif gap_closed:
                exit_now = True
            elif stop_hit:
                exit_now = True
            elif not same_session:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_low = None
                entry_idx_date = None

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits