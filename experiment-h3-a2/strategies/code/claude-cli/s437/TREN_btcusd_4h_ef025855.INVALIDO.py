import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rank_window": (40, 240, "int"),
    "p_hi": (0.75, 0.95, "float"),
    "p_lo": (0.25, 0.65, "float"),
    "confirm_bars": (1, 5, "int"),
    "atr_stop_mult": (3.0, 8.0, "float"),
}


def indicators(df, rank_window, p_hi, p_lo, confirm_bars, atr_stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    def pct_rank_below(window):
        out = np.full(len(close), np.nan)
        vals = close.values
        for i in range(len(vals)):
            if i < window:
                continue
            past = vals[i - window:i]  # últimas `window` barras, excluyendo la actual
            out[i] = np.mean(past < vals[i])
        return out

    rank = pd.Series(pct_rank_below(rank_window), index=df.index)

    close_shift = close.shift(confirm_bars)
    confirm_delta = close - close_shift

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=30, min_periods=30).mean()

    out = pd.DataFrame(index=df.index)
    out["rank"] = rank
    out["confirm_delta"] = confirm_delta
    out["atr"] = atr
    out["atr_stop_level"] = close - atr_stop_mult * atr
    out["p_hi"] = p_hi
    out["p_lo"] = p_lo
    return out


def generate_signals(df, rank_window, p_hi, p_lo, confirm_bars, atr_stop_mult):
    ind = indicators(df, rank_window, p_hi, p_lo, confirm_bars, atr_stop_mult)
    close = df["close"]

    rank = ind["rank"]
    confirm_ok = ind["confirm_delta"] > 0
    atr = ind["atr"]

    valid = rank.notna() & confirm_ok.notna() & atr.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan

    idx = df.index
    for i in range(len(idx)):
        if not valid.iloc[i]:
            continue

        r = rank.iloc[i]
        c = close.iloc[i]
        a = atr.iloc[i]

        if not in_position:
            if r >= p_hi and confirm_ok.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = c
        else:
            stop_level = entry_price - atr_stop_mult * a
            if r <= p_lo or c < stop_level:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan

    return entries, exits