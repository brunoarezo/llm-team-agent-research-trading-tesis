import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "mult_atr": (1.0, 3.0, "float"),
    "cierre_pos": (0.5, 0.9, "float"),
    "lookback_ret": (2, 8, "int"),
    "hold_max": (3, 20, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n).mean()


def indicators(df, atr_n, mult_atr, cierre_pos, lookback_ret, hold_max):
    atr = _atr(df, atr_n)
    atr_prev = atr.shift(1)
    bar_range = df["high"] - df["low"]
    close_pos_in_range = (df["close"] - df["low"]) / bar_range.replace(0, np.nan)
    ret_acum = df["close"].pct_change().rolling(lookback_ret).sum()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["bar_range"] = bar_range
    out["range_over_atr"] = bar_range / atr_prev.replace(0, np.nan)
    out["is_bearish_bar"] = (df["close"] < df["open"]).astype(int)
    out["close_pos_in_range"] = close_pos_in_range
    out["ret_acum"] = ret_acum
    out["umbral_pos"] = cierre_pos
    out["umbral_mult_atr"] = mult_atr
    return out


def generate_signals(df, atr_n, mult_atr, cierre_pos, lookback_ret, hold_max):
    ind = indicators(df, atr_n, mult_atr, cierre_pos, lookback_ret, hold_max)

    bar_range = ind["bar_range"]
    atr_prev = ind["atr_prev"]

    cond_expansion = bar_range > (mult_atr * atr_prev)
    cond_bearish = df["close"] < df["open"]
    cond_close_high = df["close"] > (df["low"] + cierre_pos * bar_range)
    cond_neg_ret = ind["ret_acum"] < 0

    valid = atr_prev.notna() & bar_range.notna() & (bar_range > 0)

    entries = cond_expansion & cond_bearish & cond_close_high & cond_neg_ret & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    entry_idx = np.where(entries.values)[0]

    in_position = False
    entry_i = -1
    entry_high = np.nan
    entry_low = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            if (
                close[i] > entry_high
                or close[i] < entry_low
                or bars_held >= hold_max
            ):
                exits.iloc[i] = True
                in_position = False

        if not in_position and entries.iloc[i]:
            in_position = True
            entry_i = i
            entry_high = high[i]
            entry_low = low[i]

    return entries, exits