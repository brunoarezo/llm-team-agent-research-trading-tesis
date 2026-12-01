import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_len": (60, 400, "int"),
    "ratio_vol_min": (0.8, 1.6, "float"),
}


def _realized_vol(close, vol_len):
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(vol_len, min_periods=vol_len).std()


def _is_last_bar_of_day(index):
    idx = pd.Series(index, index=index)
    day = idx.index.normalize()
    day_arr = np.asarray(day)
    is_last = np.empty(len(idx), dtype=bool)
    # bar is last-of-day if next bar belongs to a different day (or no next bar)
    is_last[:-1] = day_arr[1:] != day_arr[:-1]
    is_last[-1] = True
    return pd.Series(is_last, index=index)


def indicators(df_a, df_b, vol_len, ratio_vol_min):
    common_index = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_index, "close"]
    close_b = df_b.loc[common_index, "close"]

    vol_a = _realized_vol(close_a, vol_len)
    vol_b = _realized_vol(close_b, vol_len)
    ratio_vol = vol_a / vol_b

    is_last_bar = _is_last_bar_of_day(common_index)

    out = pd.DataFrame(index=common_index)
    out["close_a"] = close_a
    out["close_b"] = close_b
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["ratio_vol"] = ratio_vol
    out["is_last_bar"] = is_last_bar
    out["cheap_spread"] = is_last_bar & (ratio_vol > ratio_vol_min)

    return out


def generate_signals(df_a, df_b, vol_len, ratio_vol_min):
    ind = indicators(df_a, df_b, vol_len, ratio_vol_min)
    index = ind.index

    is_last_bar = ind["is_last_bar"]
    cheap_spread = ind["cheap_spread"].fillna(False)

    # Entry: at the last bar of the regular session, if regime condition holds -> long spread (long A, short B)
    entradas_largo = cheap_spread.copy()

    # Exit: at the first bar of the next regular session (i.e., bar following a last-of-day bar
    # that previously triggered an entry). Since we close every overnight position at the very
    # next bar after it was last-of-day, exit happens on bars that are NOT last-of-day and whose
    # previous bar WAS last-of-day (i.e., first bar of a new session).
    prev_was_last_bar = is_last_bar.shift(1).fillna(False).astype(bool)
    salidas_largo = prev_was_last_bar & (~is_last_bar)

    # No short-spread logic in this strategy: spread is only ever entered long (long A, short B)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto