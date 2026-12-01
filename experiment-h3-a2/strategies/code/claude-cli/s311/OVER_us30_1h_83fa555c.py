import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (14, 21, "int"),
    "atr_n": (2, 10, "int"),
    "vol_lookback": (60, 400, "float"),
    "vol_decile": (0.80, 0.98, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, close_hour, atr_n, vol_lookback, vol_decile):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    lookback = int(vol_lookback)
    vol_threshold = atr.rolling(window=lookback, min_periods=lookback).quantile(vol_decile)

    hour = df.index.hour
    is_close_bar = pd.Series(hour == close_hour, index=df.index)

    is_next_bar_new_session = pd.Series(False, index=df.index)
    if len(df) > 1:
        hour_arr = df.index.hour
        prev_hour_ge = np.concatenate([[False], hour_arr[:-1] >= close_hour])
        is_next_bar_new_session = pd.Series(
            (hour_arr < close_hour) & prev_hour_ge, index=df.index
        )

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "vol_threshold": vol_threshold,
            "is_close_bar": is_close_bar.astype(float),
            "is_reopen_bar": is_next_bar_new_session.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, close_hour, atr_n, vol_lookback, vol_decile):
    ind = indicators(df, close_hour, atr_n, vol_lookback, vol_decile)

    is_close_bar = ind["is_close_bar"] > 0.5
    is_reopen_bar = ind["is_reopen_bar"] > 0.5

    not_high_vol = ind["atr"] <= ind["vol_threshold"]

    entries = is_close_bar & not_high_vol & ind["atr"].notna() & ind["vol_threshold"].notna()
    exits = is_reopen_bar

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits