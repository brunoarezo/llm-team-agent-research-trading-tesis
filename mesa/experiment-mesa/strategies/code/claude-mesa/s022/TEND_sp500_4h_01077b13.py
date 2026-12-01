import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (4, 20, "int"),
    "m": (6, 25, "int"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, k, m):
    k = int(k)
    m = int(m)
    c = 0.6
    atr_len = 14

    close = df["close"]
    tr = _true_range(df)

    atr14 = tr.rolling(atr_len).mean().shift(1)
    T = close.rolling(k).max().shift(1)
    threshold = T + c * atr14
    cond2 = (close > threshold) & threshold.notna()

    out = pd.DataFrame(index=df.index)
    out["T"] = T
    out["atr14"] = atr14
    out["umbral_entrada"] = threshold
    out["cond2"] = cond2.astype(float)
    return out


def generate_signals(df, k, m):
    k = int(k)
    m = int(m)
    c = 0.6
    atr_len = 14

    close = df["close"]
    tr = _true_range(df)

    atr14 = tr.rolling(atr_len).mean().shift(1)
    T = close.rolling(k).max().shift(1)
    threshold = T + c * atr14
    cond2 = (close > threshold) & threshold.notna()

    hours = df.index.hour
    operable = np.isin(hours, [8, 12, 16, 20])

    hold_bars = min(max(k, 4), 10)

    n = len(df)
    close_vals = close.to_numpy()
    atr_vals = atr14.to_numpy()
    T_vals = T.to_numpy()
    cond2_vals = cond2.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_level = np.nan
    entry_pos = -1
    last_cond2_pos = -10**9

    for i in range(n):
        if not in_position:
            if operable[i] and cond2_vals[i]:
                dormancy_ok = (i - last_cond2_pos) > m
                if dormancy_ok:
                    entries[i] = True
                    in_position = True
                    entry_level = T_vals[i]
                    entry_pos = i
        else:
            if operable[i]:
                bars_since = i - entry_pos
                atr_i = atr_vals[i]
                cond_a = (not np.isnan(atr_i)) and (close_vals[i] < entry_level - c * atr_i)
                cond_b = bars_since >= hold_bars
                if cond_a or cond_b:
                    exits[i] = True
                    in_position = False
                    entry_level = np.nan
                    entry_pos = -1

        if cond2_vals[i]:
            last_cond2_pos = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s