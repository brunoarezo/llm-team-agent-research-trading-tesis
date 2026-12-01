import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_fast": (2, 8, "int"),
    "w_slow": (50, 95, "int"),
    "vol_mult": (1.15, 1.7, "float"),
    "hold": (6, 15, "int"),
}


def indicators(df, w_fast, w_slow, vol_mult, hold):
    close = df["close"]
    open_ = df["open"]

    log_ret = np.log(close / close.shift(1))

    vol_fast = log_ret.rolling(window=w_fast, min_periods=w_fast).std()
    vol_slow = log_ret.rolling(window=w_slow, min_periods=w_slow).std()

    vol_ratio = vol_fast / vol_slow
    vol_expansion = vol_ratio > vol_mult

    turn_up = (close > open_) & (close > close.shift(1))

    ma20 = close.rolling(window=20, min_periods=20).mean()
    below_ma20 = close < ma20

    is_midnight = df.index.hour == 0

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_fast"] = vol_fast
    out["vol_slow"] = vol_slow
    out["vol_ratio"] = vol_ratio
    out["vol_expansion"] = vol_expansion.astype(float)
    out["turn_up"] = turn_up.astype(float)
    out["ma20"] = ma20
    out["below_ma20"] = below_ma20.astype(float)
    out["is_midnight"] = is_midnight.astype(float)

    return out


def generate_signals(df, w_fast, w_slow, vol_mult, hold):
    close = df["close"]
    open_ = df["open"]

    log_ret = np.log(close / close.shift(1))

    vol_fast = log_ret.rolling(window=w_fast, min_periods=w_fast).std()
    vol_slow = log_ret.rolling(window=w_slow, min_periods=w_slow).std()

    vol_ratio = vol_fast / vol_slow
    vol_expansion = vol_ratio > vol_mult

    turn_up = (close > open_) & (close > close.shift(1))

    ma20 = close.rolling(window=20, min_periods=20).mean()
    below_ma20 = close < ma20

    is_midnight = df.index.hour == 0
    not_midnight = ~pd.Series(is_midnight, index=df.index)

    entries = vol_expansion & turn_up & below_ma20 & not_midnight
    entries = entries.fillna(False)

    above_ma20 = close > ma20
    above_ma20 = above_ma20.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            exit_signal = bool(above_ma20.iloc[i]) or (bars_held >= hold)

            if exit_signal:
                if is_midnight[i]:
                    # defer to the next operable bar (close); if it's the
                    # last bar, exit here to avoid an unclosed position
                    if i + 1 < n:
                        continue
                    else:
                        exits.iloc[i] = True
                        in_position = False
                        entry_idx = -1
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1

    # entries cannot occur on bars where we're already in position
    # (loop above already enforces mutual exclusivity in practice,
    # but ensure no entry flagged on same bar as an unresolved exit chain)
    entries = entries & (~exits)

    return entries, exits