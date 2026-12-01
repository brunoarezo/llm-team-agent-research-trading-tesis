import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_atr": (0.4, 2.0, "float"),
    "v_thr": (1.0, 1.4, "float"),
    "atr_n": (40, 160, "int"),
    "vol_n": (30, 120, "int"),
}


def indicators(df, drop_atr, v_thr, atr_n, vol_n):
    hour = df.index.hour

    tr = (df["high"] - df["low"])
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    is_h16 = (hour == 16)
    is_h20 = (hour == 20)

    vol_h16 = df["volume"].where(is_h16)
    vol_h16_ffill = vol_h16.ffill()
    med_vol_h16 = vol_h16_ffill.rolling(vol_n, min_periods=vol_n).median().shift(1)
    med_vol_h16 = med_vol_h16.where(is_h16)

    close_h20 = df["close"].where(is_h20)
    c_prev = close_h20.ffill().shift(1)
    c_prev = c_prev.where(is_h16)

    drop_threshold = c_prev - drop_atr * atr
    drop_threshold = drop_threshold.where(is_h16)

    concession = (c_prev - df["close"]).where(is_h16)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["c_prev"] = c_prev
    out["drop_threshold"] = drop_threshold
    out["med_vol_h16"] = med_vol_h16
    out["concession"] = concession
    out["hour"] = hour
    return out


def generate_signals(df, drop_atr, v_thr, atr_n, vol_n):
    ind = indicators(df, drop_atr, v_thr, atr_n, vol_n)
    hour = df.index.hour

    is_h16 = (hour == 16)
    is_h20 = (hour == 20)

    has_c_prev = ind["c_prev"].notna()
    has_med_vol = ind["med_vol_h16"].notna()
    has_atr = ind["atr"].notna()

    cond_drop = df["close"] <= ind["drop_threshold"]
    cond_vol = df["volume"] >= (v_thr * ind["med_vol_h16"])

    entries = (
        is_h16
        & has_c_prev
        & has_atr
        & has_med_vol
        & cond_drop
        & cond_vol
    ).fillna(False)

    exits = pd.Series(is_h20, index=df.index)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits