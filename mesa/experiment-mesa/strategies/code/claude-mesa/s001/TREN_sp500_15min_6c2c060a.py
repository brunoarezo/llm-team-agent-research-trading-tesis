import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_len": (384, 1248, "int"),
    "trail_atr": (8, 18, "float"),
}

NEG_STREAK = 240
REFRACTORY = 240
ATR_LEN = 96


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, mom_len, trail_atr):
    close = df["close"]
    mom_len = int(mom_len)

    mom = close / close.shift(mom_len) - 1.0

    tr = _true_range(df)
    atr = tr.rolling(ATR_LEN).mean()

    neg_count = (mom <= 0).rolling(NEG_STREAK).sum()
    streak_ok = neg_count == NEG_STREAK

    cross_up = (mom > 0) & (mom.shift(1) <= 0) & streak_ok.shift(1).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["atr"] = atr
    out["cross_up"] = cross_up.fillna(False)
    return out


def generate_signals(df, mom_len, trail_atr):
    ind = indicators(df, mom_len, trail_atr)
    close = df["close"]
    n = len(df)

    cross_up = ind["cross_up"].to_numpy()
    atr = ind["atr"].to_numpy()
    close_v = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -10**9
    max_close = -np.inf
    last_entry_bar = -10**9

    for i in range(n):
        if in_position:
            if close_v[i] > max_close:
                max_close = close_v[i]
            a = atr[i]
            if not np.isnan(a) and close_v[i] <= max_close - trail_atr * a:
                exits[i] = True
                in_position = False
                max_close = -np.inf
                continue

        if not in_position:
            if cross_up[i] and (i - last_entry_bar) > REFRACTORY:
                entries[i] = True
                in_position = True
                last_entry_bar = i
                entry_idx = i
                max_close = close_v[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s