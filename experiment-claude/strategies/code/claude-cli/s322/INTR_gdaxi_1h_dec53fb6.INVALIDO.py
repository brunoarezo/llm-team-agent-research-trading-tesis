import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_offset": (2, 8, "int"),
    "caida_mult": (0.3, 2.0, "float"),
    "ma_n": (5, 40, "int"),
    "atr_n": (5, 30, "int"),
    "hold_overnight": (0, 1, "int"),
}


def _session_day(index):
    return index.normalize()


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, entry_offset, caida_mult, ma_n, atr_n, hold_overnight):
    day = _session_day(df.index)
    open_session = df.groupby(day)["open"].transform("first")

    session_ret = df["close"] - open_session
    atr = _atr(df, atr_n)
    ma = df["close"].rolling(ma_n, min_periods=ma_n).mean()

    bar_range = df["high"] - df["low"]
    avg_range = bar_range.rolling(atr_n, min_periods=atr_n).mean()
    median_window = max(atr_n * 5, atr_n + 1)
    range_median = avg_range.rolling(median_window, min_periods=median_window).median()

    bars_in_day = df.groupby(day).cumcount()
    day_size = df.groupby(day)["open"].transform("size")
    bars_from_end = day_size - 1 - bars_in_day
    is_target_bar = bars_from_end == entry_offset
    is_last_bar = bars_from_end == 0
    is_first_bar = bars_in_day == 0

    out = pd.DataFrame(index=df.index)
    out["session_ret"] = session_ret
    out["atr"] = atr
    out["ma"] = ma
    out["avg_range"] = avg_range
    out["range_median"] = range_median
    out["is_target_bar"] = is_target_bar.astype(int)
    out["is_last_bar"] = is_last_bar.astype(int)
    out["is_first_bar"] = is_first_bar.astype(int)
    out["bars_from_end"] = bars_from_end
    return out


def generate_signals(df, entry_offset, caida_mult, ma_n, atr_n, hold_overnight):
    ind = indicators(df, entry_offset, caida_mult, ma_n, atr_n, hold_overnight)

    cond_caida = ind["session_ret"] < (-caida_mult * ind["atr"])
    cond_below_ma = df["close"] < ind["ma"]
    cond_range_relevante = ind["avg_range"] > ind["range_median"]

    signal_bar = (
        (ind["is_target_bar"] == 1)
        & cond_caida
        & cond_below_ma
        & cond_range_relevante
    )

    entries = signal_bar.shift(1).fillna(False).astype(bool)

    if hold_overnight:
        exits = (ind["is_first_bar"] == 1).shift(-0)
        exits = ind["is_first_bar"].astype(bool)
        exits = exits & ~ind["is_target_bar"].astype(bool)
        exits = (ind["is_first_bar"] == 1)
    else:
        exits = (ind["is_last_bar"] == 1)

    entries = entries.reindex(df.index).fillna(False)
    exits = exits.reindex(df.index).fillna(False)

    return entries, exits