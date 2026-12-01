import pandas as pd
import numpy as np

PARAM_SPACE = {
    "asia_start_hour": (18, 23, "int"),
    "europe_open_hour": (6, 9, "int"),
    "k_drop": (0.3, 2.0, "float"),
    "atr_window": (5, 30, "int"),
    "hold_bars": (3, 12, "int"),
}


def _session_asia_return(df, asia_start_hour, europe_open_hour):
    hours = df.index.hour
    is_asia = pd.Series(False, index=df.index)
    if asia_start_hour < europe_open_hour:
        is_asia = (hours >= asia_start_hour) & (hours < europe_open_hour)
    else:
        is_asia = (hours >= asia_start_hour) | (hours < europe_open_hour)
    is_asia = pd.Series(is_asia, index=df.index)

    day_marker = pd.Series(np.arange(len(df)), index=df.index)
    session_id = (~is_asia).cumsum()
    session_id = session_id.where(is_asia)

    asia_close = df["close"].where(is_asia)
    asia_open = df["close"].where(is_asia)

    grp = session_id.dropna()
    first_close = df["close"].groupby(session_id).transform("first")
    last_close = df["close"].groupby(session_id).transform("last")
    ret_asia_raw = (last_close / first_close) - 1.0
    ret_asia_raw = ret_asia_raw.where(is_asia)

    ret_asia_by_session = ret_asia_raw.groupby(session_id).transform("last")

    is_first_europe_bar = (~is_asia) & (is_asia.shift(1).fillna(False))

    return ret_asia_by_session, is_asia, is_first_europe_bar


def indicators(df, asia_start_hour, europe_open_hour, k_drop, atr_window, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_window, min_periods=atr_window).mean()
    atr_rel = atr / close

    ret_asia_by_session, is_asia, is_first_europe_bar = _session_asia_return(
        df, asia_start_hour, europe_open_hour
    )

    # Forward-fill the last completed asian-session return onto subsequent bars
    # (using only information available up to the current closed bar).
    ret_asia_ffill = ret_asia_by_session.ffill()
    # Ensure we never leak the current (possibly still-forming asian) session's
    # value onto a bar that is itself still inside that session: only expose
    # it once the session has fully transitioned to europe bars.
    ret_asia_completed = ret_asia_ffill.where(~is_asia)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_rel"] = atr_rel
    out["ret_asia"] = ret_asia_completed
    out["is_asia"] = is_asia.astype(float)
    out["is_first_europe_bar"] = is_first_europe_bar.astype(float)
    out["bar_open_gt"] = (close > df["open"]).astype(float)

    return out


def generate_signals(df, asia_start_hour, europe_open_hour, k_drop, atr_window, hold_bars):
    ind = indicators(df, asia_start_hour, europe_open_hour, k_drop, atr_window, hold_bars)

    close = df["close"]
    open_ = df["open"]

    ret_asia = ind["ret_asia"]
    atr_rel = ind["atr_rel"]
    is_first_europe_bar = ind["is_first_europe_bar"] > 0.5

    weak_asia_drop = ret_asia <= (-k_drop * atr_rel)
    bullish_europe_bar = close > open_

    entries = is_first_europe_bar & weak_asia_drop & bullish_europe_bar
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.where(entries.to_numpy())[0]

    exits = pd.Series(False, index=df.index)

    atr = ind["atr"]
    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        entry_atr = atr_vals[i]
        if np.isnan(entry_atr):
            continue
        stop_price = entry_price - k_drop * 0 - 0  # placeholder, replaced below
        stop_price = entry_price - entry_atr  # base stop distance uses k_stop-like ATR multiple
        target_exit = min(i + hold_bars, n - 1)

        exit_i = None
        for j in range(i + 1, min(i + hold_bars + 1, n)):
            if close_vals[j] <= entry_price - entry_atr:
                exit_i = j
                break
        if exit_i is None:
            exit_i = target_exit
        exits.iloc[exit_i] = True

    return entries, exits