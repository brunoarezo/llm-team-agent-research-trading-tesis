import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (5, 30, "int"),
    "comp_pct": (0.15, 0.5, "float"),
    "breakout_n": (10, 60, "int"),
    "trail_atr": (1.0, 5.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, comp_n, comp_pct, breakout_n, trail_atr, hold_max):
    tr = _true_range(df)

    atr_comp = tr.rolling(comp_n, min_periods=comp_n).mean()

    lookback = 250
    rank_pct = atr_comp.rolling(lookback, min_periods=comp_n).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    prior_high = df["high"].shift(1).rolling(breakout_n, min_periods=breakout_n).max()

    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_comp"] = atr_comp
    out["rank_pct"] = rank_pct
    out["prior_high"] = prior_high
    out["atr14"] = atr14
    out["compressed"] = rank_pct < comp_pct
    out["breakout"] = df["close"] > prior_high
    return out


def generate_signals(df, comp_n, comp_pct, breakout_n, trail_atr, hold_max):
    ind = indicators(df, comp_n, comp_pct, breakout_n, trail_atr, hold_max)

    entries = (ind["compressed"] & ind["breakout"]).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    atr14 = ind["atr14"].to_numpy()
    entries_arr = entries.to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    max_since_entry = -np.inf

    for i in range(n):
        if in_position:
            bars_held += 1
            if close[i] > max_since_entry:
                max_since_entry = close[i]

            atr_val = atr14[i]
            trail_stop = max_since_entry - trail_atr * atr_val if not np.isnan(atr_val) else -np.inf

            hit_trail = close[i] < trail_stop
            hit_time = bars_held >= hold_max

            if hit_trail or hit_time:
                exits[i] = True
                in_position = False
                bars_held = 0
                max_since_entry = -np.inf
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0
            max_since_entry = close[i]

    exits_series = pd.Series(exits, index=df.index)
    return entries, exits_series