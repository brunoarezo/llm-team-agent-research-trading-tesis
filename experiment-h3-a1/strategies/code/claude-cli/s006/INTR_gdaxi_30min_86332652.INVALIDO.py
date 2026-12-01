import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "thresh_mult": (0.1, 1.0, "float"),
    "vol_lookback": (10, 40, "int"),
    "decision_hour": (11, 15, "int"),
}


def _daily_atr_prev(df, atr_period):
    day = df.index.normalize()
    daily = df.groupby(day).agg(
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_prev = atr.shift(1)
    return atr_prev


def indicators(df, atr_period, thresh_mult, vol_lookback, decision_hour):
    day = df.index.normalize()

    atr_prev_daily = _daily_atr_prev(df, atr_period)
    atr_prev = pd.Series(day.map(atr_prev_daily), index=df.index)

    session_open = df.groupby(day)["open"].transform("first")
    session_return = df["close"] - session_open
    atr_ratio = pd.Series(
        np.where(atr_prev > 0, session_return / atr_prev, np.nan),
        index=df.index,
    )

    cum_vol_session = df.groupby(day)["volume"].cumsum()

    is_decision_bar = pd.Series(
        (df.index.hour == decision_hour) & (df.index.minute == 0), index=df.index
    )

    dec_vol = pd.Series(
        np.where(is_decision_bar, cum_vol_session.values, np.nan), index=df.index
    ).dropna()
    dec_vol.index = day[is_decision_bar.values]
    dec_vol = dec_vol[~dec_vol.index.duplicated(keep="first")]

    median_vol_prev_daily = (
        dec_vol.rolling(vol_lookback, min_periods=vol_lookback).median().shift(1)
    )
    median_vol_prev = pd.Series(day.map(median_vol_prev_daily), index=df.index)

    cummin_low = df.groupby(day)["low"].cummin()
    pre_entry_raw = pd.Series(
        np.where(is_decision_bar, cummin_low.values, np.nan), index=df.index
    )
    pre_entry_min_low = pre_entry_raw.groupby(day).ffill()

    out = pd.DataFrame(
        {
            "session_return": session_return,
            "atr_prev": atr_prev,
            "atr_ratio": atr_ratio,
            "cum_vol_session": cum_vol_session,
            "median_vol_prev": median_vol_prev,
            "pre_entry_min_low": pre_entry_min_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, thresh_mult, vol_lookback, decision_hour):
    day = df.index.normalize()
    ind = indicators(df, atr_period, thresh_mult, vol_lookback, decision_hour)

    is_decision_bar = pd.Series(
        (df.index.hour == decision_hour) & (df.index.minute == 0), index=df.index
    )

    cond_ret = ind["atr_ratio"] > thresh_mult
    cond_vol = ind["cum_vol_session"] > ind["median_vol_prev"]

    entries = is_decision_bar & cond_ret.fillna(False) & cond_vol.fillna(False)

    ts = pd.Series(df.index, index=df.index)
    last_ts_of_day = ts.groupby(day).transform("max")
    is_last_bar = ts.eq(last_ts_of_day)

    early_exit = df["close"] < ind["pre_entry_min_low"]
    exits = is_last_bar | early_exit.fillna(False)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits