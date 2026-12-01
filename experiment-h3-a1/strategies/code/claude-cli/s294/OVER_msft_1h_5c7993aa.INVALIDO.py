import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_umbral": (-0.02, 0.02, "float"),
    "atr_n": (5, 30, "int"),
    "vol_max": (1.2, 4.0, "float"),
    "vol_med_n": (30, 120, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, ret_umbral, atr_n, vol_max, vol_med_n):
    sess = _session_id(df.index)

    day_open = df.groupby(sess)["open"].transform("first")
    intraday_ret = (df["close"] - day_open) / day_open

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median = atr.rolling(vol_med_n, min_periods=vol_med_n).median()
    vol_ratio = atr / atr_median

    is_last_bar = sess != sess.shift(-1)
    is_first_bar = sess != sess.shift(1)

    out = pd.DataFrame(index=df.index)
    out["intraday_ret"] = intraday_ret
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["vol_ratio"] = vol_ratio
    out["is_last_bar"] = is_last_bar
    out["is_first_bar"] = is_first_bar
    return out


def generate_signals(df, ret_umbral, atr_n, vol_max, vol_med_n):
    ind = indicators(df, ret_umbral, atr_n, vol_max, vol_med_n)

    weak_close = ind["intraday_ret"] < ret_umbral
    vol_ok = ind["vol_ratio"] <= vol_max

    entries = ind["is_last_bar"] & weak_close & vol_ok & ind["vol_ratio"].notna()
    exits = ind["is_first_bar"].copy()

    # Nunca entrar y salir en la misma barra (la última barra de un día no
    # puede ser también la primera del siguiente).
    exits = exits & (~entries)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits