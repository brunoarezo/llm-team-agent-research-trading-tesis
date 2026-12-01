import numpy as np
import pandas as pd

PARAM_SPACE = {
    "age_c": (0.1, 0.6, "float"),
    "stop_atr": (1.5, 5.0, "float"),
    "tp_r": (2.0, 6.0, "float"),
}

_WINDOW = 30
_BAND_HALF = 0.15
_VOL_LOOKBACK = 60
_ATR_PERIOD = 14
_HOLD_BARS = 72
_OPERABLE_HOURS = (4, 8, 12, 16, 20)


def _recent_argmax_pos(arr):
    rev = arr[::-1]
    q = np.argmax(rev)
    p = len(arr) - 1 - q
    return float(p)


def indicators(df, age_c, stop_atr, tp_r):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    shifted_high = high.shift(1)
    hmax = shifted_high.rolling(_WINDOW).max()
    pos = shifted_high.rolling(_WINDOW).apply(_recent_argmax_pos, raw=True)
    k = _WINDOW - pos
    age = k / _WINDOW

    hour_s = pd.Series(np.asarray(df.index.hour), index=df.index)
    vol_median = volume.groupby(hour_s).transform(
        lambda s: s.shift(1).rolling(_VOL_LOOKBACK, min_periods=1).median()
    )
    vol_ratio = volume / vol_median

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_raw = tr.rolling(_ATR_PERIOD).mean()
    atr = atr_raw.shift(1)

    band_low = age_c - _BAND_HALF
    band_high = age_c + _BAND_HALF
    stop_distance = stop_atr * atr
    tp_distance = tp_r * stop_distance

    out = pd.DataFrame(index=df.index)
    out["hmax"] = hmax
    out["age"] = age
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    out["band_low"] = band_low
    out["band_high"] = band_high
    out["stop_distance"] = stop_distance
    out["tp_distance"] = tp_distance
    return out


def generate_signals(df, age_c, stop_atr, tp_r):
    ind = indicators(df, age_c, stop_atr, tp_r)

    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    hmax = ind["hmax"]
    age = ind["age"]
    vol_ratio = ind["vol_ratio"]
    atr = ind["atr"]

    ruptura = close > hmax
    band_cond = (age >= (age_c - _BAND_HALF)) & (age <= (age_c + _BAND_HALF))
    participation_cond = vol_ratio <= 1.25

    signal = (
        ruptura
        & band_cond
        & participation_cond
        & hmax.notna()
        & age.notna()
        & vol_ratio.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hour_arr = np.asarray(df.index.hour)
    signal_arr = signal.values
    open_arr = open_.values
    high_arr = high.values
    low_arr = low.values
    atr_arr = atr.values

    operable = set(_OPERABLE_HOURS)

    i = 0
    while i < n - 1:
        if signal_arr[i] and hour_arr[i + 1] != 0:
            e = i + 1
            a = atr_arr[e]
            if a is not None and not (isinstance(a, float) and np.isnan(a)) and a > 0:
                entries.iloc[e] = True
                entry_price = open_arr[e]
                stop_level = entry_price - stop_atr * a
                r = entry_price - stop_level
                tp_level = entry_price + tp_r * r

                j = e
                exited = False
                while j < n:
                    if hour_arr[j] in operable:
                        if low_arr[j] <= stop_level:
                            exits.iloc[j] = True
                            exited = True
                            break
                        elif high_arr[j] >= tp_level:
                            exits.iloc[j] = True
                            exited = True
                            break
                        elif (j - e) >= _HOLD_BARS:
                            exits.iloc[j] = True
                            exited = True
                            break
                    j += 1

                if not exited:
                    exits.iloc[n - 1] = True
                    j = n - 1

                i = j
        i += 1

    return entries, exits