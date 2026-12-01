import numpy as np
import pandas as pd

PARAM_SPACE = {
    "w_anchor": (60, 220, "int"),
    "k_pos": (0.6, 0.98, "float"),
    "v_frac": (0.5, 2.0, "float"),
    "m_trail": (4, 16, "int"),
}


def indicators(df, w_anchor, k_pos, v_frac, m_trail):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    rng_safe = rng.replace(0, np.nan)

    pos_ratio = (close - low) / rng_safe
    sma_anchor = close.shift(1).rolling(window=w_anchor, min_periods=w_anchor).mean()
    median_range20 = rng.shift(1).rolling(window=20, min_periods=20).median()
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "pos_ratio": pos_ratio,
            "sma_anchor": sma_anchor,
            "range": rng,
            "median_range20": median_range20,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_anchor, k_pos, v_frac, m_trail):
    ind = indicators(df, w_anchor, k_pos, v_frac, m_trail)

    close = df["close"]
    low = df["low"]
    hour = df.index.hour

    anchor_bar = (hour == 16) | (hour == 20)

    cond_a = (ind["pos_ratio"] >= k_pos).fillna(False)
    cond_b = (close > ind["sma_anchor"]).fillna(False)
    cond_c = (ind["range"] <= (v_frac * ind["median_range20"])).fillna(False)

    raw_entry = (pd.Series(anchor_bar, index=df.index) & cond_a & cond_b & cond_c).fillna(False)

    operable = hour != 0

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    low_vals = low.values
    raw_entry_vals = raw_entry.values
    operable_vals = operable
    max_hold = 6 * m_trail

    in_pos = False
    bars_since_entry = 0
    operable_lows = []

    for i in range(n):
        if in_pos and operable_vals[i]:
            bars_since_entry += 1

            if len(operable_lows) >= m_trail:
                trail_min = min(operable_lows[-m_trail:])
                stop_hit = close_vals[i] < trail_min
            else:
                stop_hit = False

            time_hit = bars_since_entry >= max_hold

            if stop_hit or time_hit:
                exits[i] = True
                in_pos = False
                bars_since_entry = 0

        if (not in_pos) and raw_entry_vals[i]:
            entries[i] = True
            in_pos = True
            bars_since_entry = 0

        if operable_vals[i]:
            operable_lows.append(low_vals[i])

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits