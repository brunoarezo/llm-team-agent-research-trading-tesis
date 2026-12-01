import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_win": (10, 80, "int"),
    "comp_q": (0.10, 0.45, "float"),
    "trail_atr": (1.0, 4.0, "float"),
    "hold_max": (6, 80, "int"),
}


def indicators(df, range_win, comp_q, trail_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hh = high.rolling(range_win).max().shift(1)
    ll = low.rolling(range_win).min().shift(1)
    width = (hh - ll) / close

    comp_rank = width.rolling(500, min_periods=50).apply(
        lambda s: (s.iloc[-1] <= s).mean() if len(s.dropna()) > 0 else np.nan,
        raw=False,
    )

    compressed = comp_rank <= comp_q

    breakout_now = close > hh

    prev_close = close.shift(1)
    prev_hh = hh.shift(1)
    breakout_prev = prev_close > prev_hh
    compressed_prev = compressed.shift(1)

    persist_confirm = breakout_prev & (close > prev_hh) & compressed_prev.fillna(False)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["hh"] = hh
    out["ll"] = ll
    out["width"] = width
    out["comp_rank"] = comp_rank
    out["compressed"] = compressed.astype(float)
    out["breakout_now"] = breakout_now.astype(float)
    out["persist_confirm"] = persist_confirm.astype(float)
    out["atr"] = atr
    return out


def generate_signals(df, range_win, comp_q, trail_atr, hold_max):
    ind = indicators(df, range_win, comp_q, trail_atr, hold_max)
    close = df["close"]
    ll = ind["ll"]
    hh = ind["hh"]
    atr = ind["atr"]

    persist_confirm = ind["persist_confirm"].astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_ll = np.nan
    max_since_entry = np.nan

    for i in range(n):
        if not in_position:
            if persist_confirm.iloc[i] and not pd.isna(ll.iloc[i]) and not pd.isna(atr.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_ll = ll.iloc[i]
                max_since_entry = close.iloc[i]
        else:
            px = close.iloc[i]
            if px > max_since_entry:
                max_since_entry = px

            bars_held = i - entry_idx
            cur_atr = atr.iloc[i]
            trail_level = max_since_entry - trail_atr * cur_atr if not pd.isna(cur_atr) else np.nan

            cond_falseback = px < entry_ll
            cond_trail = (not pd.isna(trail_level)) and (px <= trail_level)
            cond_time = bars_held >= hold_max

            if cond_falseback or cond_trail or cond_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_ll = np.nan
                max_since_entry = np.nan

    return entries, exits