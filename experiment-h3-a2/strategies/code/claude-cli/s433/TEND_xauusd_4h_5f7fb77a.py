import pandas as pd
import numpy as np

PARAM_SPACE = {
    "look": (15, 80, "int"),
    "breadth_q": (0.5, 0.85, "float"),
    "vol_cap": (0.5, 0.95, "float"),
    "vol_hist": (150, 700, "int"),
    "trail_atr": (1.5, 4.0, "float"),
}


def indicators(df, look, breadth_q, vol_cap, vol_hist, trail_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    close_past = close.shift(look)

    # breadth: fraction of last `look` bars whose close is above the close `look` bars before them
    above = (close > close_past).astype(float)
    breadth = above.rolling(look).mean()

    # True Range and ATR(20)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20).mean()

    # normalized vol measure: ATR20 / price
    vol_norm = atr20 / close

    # rolling quantile of vol_norm over vol_hist bars (expanding quantile using only past data)
    vol_quantile = vol_norm.rolling(vol_hist).quantile(vol_cap)

    trend_up = close > close_past

    out = pd.DataFrame(
        {
            "breadth": breadth,
            "atr20": atr20,
            "vol_norm": vol_norm,
            "vol_quantile": vol_quantile,
            "trend_up": trend_up.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, look, breadth_q, vol_cap, vol_hist, trail_atr):
    close = df["close"]
    ind = indicators(df, look, breadth_q, vol_cap, vol_hist, trail_atr)

    breadth = ind["breadth"]
    atr20 = ind["atr20"]
    vol_norm = ind["vol_norm"]
    vol_quantile = ind["vol_quantile"]
    trend_up = ind["trend_up"].astype(bool)

    vol_ok = vol_norm < vol_quantile

    entry_cond = (breadth > breadth_q) & trend_up & vol_ok
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_close_since_entry = np.nan

    close_vals = close.values
    atr_vals = atr20.values
    breadth_vals = breadth.values
    entry_vals = entry_cond.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        c = close_vals[i]
        if not in_position:
            if entry_vals[i]:
                in_position = True
                entries_arr[i] = True
                max_close_since_entry = c
        else:
            if c > max_close_since_entry:
                max_close_since_entry = c

            atr = atr_vals[i]
            b = breadth_vals[i]

            trail_stop_hit = False
            if not np.isnan(atr):
                trail_stop_hit = c < (max_close_since_entry - trail_atr * atr)

            breadth_fail = (not np.isnan(b)) and (b < 0.5)

            if trail_stop_hit or breadth_fail:
                exits_arr[i] = True
                in_position = False
                max_close_since_entry = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits