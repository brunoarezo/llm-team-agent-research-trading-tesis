import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_anchor": (60, 220, "int"),
    "k_pos": (0.70, 0.97, "float"),
    "m_trail": (4, 16, "int"),
    "hold_mult": (3, 9, "int"),
}


def indicators(df, w_anchor, k_pos, m_trail, hold_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rng = high - low
    close_pos = (close - low) / rng.replace(0, np.nan)

    anchor_mean = close.shift(1).rolling(window=w_anchor, min_periods=w_anchor).mean()

    broker_hour = df.index.hour
    is_anchor_bar = pd.Series(
        np.isin(broker_hour, [16, 20]), index=df.index
    )

    trail_low = low.shift(1).rolling(window=m_trail, min_periods=m_trail).min()

    out = pd.DataFrame(index=df.index)
    out["close_pos"] = close_pos
    out["anchor_mean"] = anchor_mean
    out["is_anchor_bar"] = is_anchor_bar
    out["trail_low"] = trail_low
    out["rng"] = rng
    return out


def generate_signals(df, w_anchor, k_pos, m_trail, hold_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    broker_hour = df.index.hour
    operable = broker_hour != 0
    is_anchor_bar = np.isin(broker_hour, [16, 20])

    rng = (high - low).values
    close_v = close.values
    low_v = low.values

    with np.errstate(invalid="ignore", divide="ignore"):
        close_pos = (close_v - low_v) / rng
    valid_rng = rng > 0

    anchor_mean = close.shift(1).rolling(window=w_anchor, min_periods=w_anchor).mean().values

    cond_low_pos = valid_rng & (close_pos <= (1 - k_pos))
    cond_trend = close_v > anchor_mean

    entry_signal = is_anchor_bar & cond_low_pos & cond_trend & ~np.isnan(anchor_mean)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    need_trail = m_trail
    hold_target = hold_mult * m_trail

    # build list of indices of operable bars for quick lookback of trailing low
    operable_idx = np.where(operable)[0]
    # map: for each bar index, how many operable bars have occurred (cumulative count)
    operable_count = np.cumsum(operable)

    operable_low_history = []  # low values of operable bars seen so far, in order

    bars_held_operable = 0

    for i in range(n):
        if operable[i]:
            # evaluate exit first if in position (based on bars already closed before this one,
            # i.e. using trailing history collected from PREVIOUS operable bars)
            if in_position:
                bars_held_operable += 1
                exit_now = False
                if len(operable_low_history) >= m_trail:
                    min_low = min(operable_low_history[-m_trail:])
                    if close_v[i] < min_low:
                        exit_now = True
                if not exit_now and bars_held_operable >= hold_target:
                    exit_now = True
                if exit_now:
                    exits[i] = True
                    in_position = False
                    bars_held_operable = 0

            # evaluate entry (only if not currently in position, after potential exit above)
            if not in_position and entry_signal[i]:
                entries[i] = True
                in_position = True
                bars_held_operable = 0

            # update operable history with this bar's low (bar is now closed)
            operable_low_history.append(low_v[i])

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits