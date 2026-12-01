import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "f": (1.0, 3.0, "float"),
    "lookback": (10, 40, "int"),
    "atr_period": (10, 30, "int"),
    "atr_mult": (0.5, 4.0, "float"),
}


def _session_return(df):
    day = df.index.normalize()
    day_open = df.groupby(day)["open"].transform("first")
    return df["close"] / day_open - 1.0


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=atr_period, min_periods=atr_period).mean()


def _hist_avg_vol_at_entry(df, vol_last2, mask_entry_time, lookback):
    # Media movil de las ultimas `lookback` sesiones del volumen de las
    # dos barras previas a la subasta, calculada SOLO con dias anteriores
    # (shift(1) sobre el subconjunto de dias, sin usar el dia actual).
    entry_idx = df.index[mask_entry_time]
    vol_at_entry = vol_last2.loc[entry_idx]
    hist = vol_at_entry.rolling(window=lookback, min_periods=lookback).mean().shift(1)
    out = pd.Series(np.nan, index=df.index)
    out.loc[entry_idx] = hist
    return out


def indicators(df, f, lookback, atr_period, atr_mult):
    hour = df.index.hour
    minute = df.index.minute
    mask_entry_time = (hour == 15) & (minute == 15)

    session_return = _session_return(df)
    vol_last2 = df["volume"] + df["volume"].shift(1)
    hist_avg_vol = _hist_avg_vol_at_entry(df, vol_last2, mask_entry_time, lookback)
    atr = _atr(df, atr_period)
    stop_distance = atr * atr_mult

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["vol_last2"] = vol_last2
    out["hist_avg_vol"] = hist_avg_vol
    out["vol_ratio"] = vol_last2 / hist_avg_vol
    out["atr"] = atr
    out["stop_distance"] = stop_distance
    return out


def generate_signals(df, f, lookback, atr_period, atr_mult):
    hour = df.index.hour
    minute = df.index.minute
    mask_entry_time = (hour == 15) & (minute == 15)
    mask_exit_time = hour >= 16  # primera barra disponible en/tras las 16:00 GMT

    session_return = _session_return(df)
    vol_last2 = df["volume"] + df["volume"].shift(1)
    hist_avg_vol = _hist_avg_vol_at_entry(df, vol_last2, mask_entry_time, lookback)
    atr = _atr(df, atr_period)

    entry_condition = (
        mask_entry_time
        & (session_return < 0.0)
        & (vol_last2 > f * hist_avg_vol)
        & atr.notna()
    ).to_numpy()

    exit_time_arr = mask_exit_time.to_numpy() if hasattr(mask_exit_time, "to_numpy") else np.asarray(mask_exit_time)
    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()
    atr_arr = atr.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    stop_price = -np.inf

    for i in range(n):
        if not in_position:
            if entry_condition[i]:
                entries[i] = True
                in_position = True
                stop_price = close_arr[i] - atr_mult * atr_arr[i]
        else:
            hit_stop = low_arr[i] <= stop_price
            time_exit = exit_time_arr[i]
            if hit_stop or time_exit:
                exits[i] = True
                in_position = False
                stop_price = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits