import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_high": (20, 60, "int"),
    "conf_atr": (-0.8, 0.4, "float"),
    "hold": (1, 4, "int"),
}


def indicators(df, k_high, conf_atr, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr20 = tr.rolling(20, min_periods=20).mean()
    atr20_pct = (atr20 / close) * 100.0

    level = high.shift(1).rolling(k_high, min_periods=k_high).max()

    hour = df.index.hour
    operable_hour = hour.isin([4, 8, 12, 16])

    breached_now = high > level
    close_confirm = close >= (level + conf_atr / 100.0 * atr20_pct * close)

    breached_prev1 = breached_now.shift(1).fillna(False)
    breached_prev2 = breached_now.shift(2).fillna(False)
    breached_prev3 = breached_now.shift(3).fillna(False)
    first_assault = ~(breached_prev1 | breached_prev2 | breached_prev3)

    out = pd.DataFrame(index=df.index)
    out["atr20_pct"] = atr20_pct
    out["level"] = level
    out["breached_now"] = breached_now.astype(float)
    out["close_confirm"] = close_confirm.astype(float)
    out["first_assault"] = first_assault.astype(float)
    out["operable_hour"] = pd.Series(operable_hour, index=df.index).astype(float)
    out["signal_low"] = low

    return out


def generate_signals(df, k_high, conf_atr, hold):
    ind = indicators(df, k_high, conf_atr, hold)

    n = len(df)
    hour = df.index.hour
    operable_hour = pd.Series(hour.isin([4, 8, 12, 16]), index=df.index)

    raw_signal = (
        ind["breached_now"].astype(bool)
        & ind["close_confirm"].astype(bool)
        & ind["first_assault"].astype(bool)
        & ~ind["level"].isna()
        & ~ind["atr20_pct"].isna()
    )

    entry_cond = raw_signal & operable_hour

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    op_hour_arr = operable_hour.to_numpy()
    entry_arr = entry_cond.to_numpy()

    in_position = False
    entry_idx = -1
    signal_low = np.nan
    hard_cap_idx = -1

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                signal_low = low[i]
                hard_cap_idx = min(i + 8, n - 1)
        else:
            time_exit = (i - entry_idx) >= hold
            invalidation_exit = close[i] < signal_low
            hard_cap_exit = i >= hard_cap_idx

            should_exit = time_exit or invalidation_exit or hard_cap_exit

            if should_exit:
                j = i
                while j < n and not op_hour_arr[j]:
                    j += 1
                if j < n:
                    exits_arr[j] = True
                    in_position = False
                    entry_idx = -1
                    signal_low = np.nan
                else:
                    in_position = False
        i += 1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits