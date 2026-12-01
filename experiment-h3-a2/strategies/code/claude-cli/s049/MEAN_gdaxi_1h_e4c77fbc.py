import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_ret": (0.3, 2.5, "float"),
    "n_std": (10, 40, "int"),
    "quartil": (0.10, 0.45, "float"),
    "k_stop": (1.0, 4.0, "float"),
    "n_atr": (10, 40, "int"),
}


def _daily_key(df):
    return pd.Series(df.index.date, index=df.index)


def _daily_ohlc(df, day_key):
    g = df.groupby(day_key)
    daily = pd.DataFrame({
        "open": g["open"].first(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "close": g["close"].last(),
    }).sort_index()
    return daily


def indicators(df, k_ret, n_std, quartil, k_stop, n_atr):
    day_key = _daily_key(df)
    daily = _daily_ohlc(df, day_key)

    ret = daily["close"] / daily["open"] - 1.0
    rng = daily["high"] - daily["low"]
    close_pos = (daily["close"] - daily["low"]) / rng.replace(0.0, np.nan)

    ret_d1 = ret.shift(1)
    ret_d2 = ret.shift(2)
    ret_sum2 = ret_d1 + ret_d2
    std_ret = ret.shift(1).rolling(n_std, min_periods=n_std).std()
    threshold = -k_ret * std_ret
    close_pos_d1 = close_pos.shift(1)

    daily_ind = pd.DataFrame({
        "ret_d1": ret_d1,
        "ret_d2": ret_d2,
        "ret_sum2": ret_sum2,
        "threshold": threshold,
        "close_pos_d1": close_pos_d1,
        "session_open": daily["open"],
    })

    hourly_ind = daily_ind.reindex(day_key.values)
    hourly_ind.index = df.index

    prev_close_h = df["close"].shift(1)
    tr_h = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close_h).abs(),
        (df["low"] - prev_close_h).abs(),
    ], axis=1).max(axis=1)
    atr_h = tr_h.rolling(n_atr, min_periods=n_atr).mean()
    atr_day = atr_h.groupby(day_key).transform("first")

    out = pd.DataFrame(index=df.index)
    out["ret_d1"] = hourly_ind["ret_d1"]
    out["ret_d2"] = hourly_ind["ret_d2"]
    out["ret_sum2"] = hourly_ind["ret_sum2"]
    out["threshold"] = hourly_ind["threshold"]
    out["close_pos_d1"] = hourly_ind["close_pos_d1"]
    out["session_open"] = hourly_ind["session_open"]
    out["atr_day"] = atr_day
    out["stop_level"] = out["session_open"] - k_stop * out["atr_day"]
    return out


def generate_signals(df, k_ret, n_std, quartil, k_stop, n_atr):
    ind = indicators(df, k_ret, n_std, quartil, k_stop, n_atr)

    hour = pd.Series(df.index.hour, index=df.index)
    open_hour = hour.min()
    close_hour = hour.max()

    valid_entry = (
        ind["ret_d1"].notna()
        & ind["ret_d2"].notna()
        & ind["threshold"].notna()
        & ind["close_pos_d1"].notna()
    )

    cond_two_down = (ind["ret_d1"] < 0.0) & (ind["ret_d2"] < 0.0)
    cond_magnitude = ind["ret_sum2"] < ind["threshold"]
    cond_weak_close = ind["close_pos_d1"] <= quartil

    entries = (hour == open_hour) & valid_entry & cond_two_down & cond_magnitude & cond_weak_close
    entries = entries.fillna(False).astype(bool)

    normal_exit = hour == close_hour
    stop_hit = ind["stop_level"].notna() & (df["low"] <= ind["stop_level"])
    exits = (normal_exit | stop_hit).fillna(False).astype(bool)

    return entries, exits