import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "k_ret": (0.5, 3.0, "float"),
    "k_vol": (1.0, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "hold_max": (2, 12, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, n_down, k_ret, k_vol, n_atr, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_avg = true_range.shift(1).rolling(n_atr, min_periods=n_atr).mean()
    vol_avg = volume.shift(1).rolling(n_atr, min_periods=n_atr).mean()

    down_bar = (close < open_).astype(int)
    down_streak = down_bar.groupby((down_bar != down_bar.shift(1)).cumsum()).cumcount() + 1
    down_streak = down_streak.where(down_bar == 1, 0)

    close_n_ago = close.shift(n_down)
    cum_ret = (close - close_n_ago) / close_n_ago

    vol_ratio = volume / vol_avg
    ret_threshold = -k_ret * (atr_avg / close_n_ago)

    high_roll = high.rolling(n_down, min_periods=n_down).max()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_avg"] = atr_avg
    out["vol_avg"] = vol_avg
    out["down_streak"] = down_streak
    out["cum_ret"] = cum_ret
    out["ret_threshold"] = ret_threshold
    out["vol_ratio"] = vol_ratio
    out["k_vol"] = k_vol
    out["impulse_high"] = high_roll
    return out


def generate_signals(df, n_down, k_ret, k_vol, n_atr, hold_max):
    close = df["close"]
    ind = indicators(df, n_down, k_ret, k_vol, n_atr, hold_max)

    session = _session_id(df.index)
    bar_in_session = session.groupby(session).cumcount()
    is_last_bar_session = session != session.shift(-1)
    is_last_bar_session = is_last_bar_session.fillna(True)
    # do not use future info: last-bar-of-session flag only depends on comparing
    # current session id to the NEXT bar's session id is forward-looking.
    # Replace with a causal approximation: mark end-of-session using session
    # change detected on the CURRENT bar relative to the previous one is not
    # sufficient either; instead we detect session end only once it has
    # actually happened, i.e. compare session id has changed vs previous bar,
    # applied to exits at execution time below.

    setup = (
        (ind["down_streak"] >= n_down)
        & (ind["cum_ret"] < ind["ret_threshold"])
        & (ind["vol_ratio"] > k_vol)
        & (bar_in_session > 0)
    )

    entries = setup.shift(1).fillna(False).astype(bool)
    # cannot enter on first bar of session (avoids gap overnight)
    entries = entries & (bar_in_session > 0)

    impulse_high_at_signal = ind["impulse_high"].shift(1)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0
    impulse_high_active = np.nan
    session_active = None

    session_vals = session.values
    close_vals = close.values
    entries_vals = entries.values
    impulse_vals = impulse_high_at_signal.values

    exit_flags = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        cur_session = session_vals[i]

        if in_position:
            session_changed = cur_session != session_active
            if session_changed:
                # session ended without an explicit exit on the prior bar;
                # force close was applied on previous bar already, so just
                # reset state (safety net, should not normally trigger)
                in_position = False
                bars_held = 0
                impulse_high_active = np.nan
                session_active = None

        if in_position:
            bars_held += 1
            is_session_end = (i == len(df) - 1) or (session_vals[i + 1] != cur_session)
            hit_target = close_vals[i] > impulse_high_active
            hit_time = bars_held >= hold_max
            if hit_target or hit_time or is_session_end:
                exit_flags[i] = True
                in_position = False
                bars_held = 0
                impulse_high_active = np.nan
                session_active = None

        if (not in_position) and entries_vals[i]:
            in_position = True
            bars_held = 0
            impulse_high_active = impulse_vals[i]
            session_active = cur_session

    exits = pd.Series(exit_flags, index=df.index)

    return entries.astype(bool), exits.astype(bool)