import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buffer_atr": (0.0, 0.75, "float"),
    "hold_bars": (2, 15, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "atr_len": (10, 150, "int"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def _asian_range(df):
    """Rango asiatico (00:00-06:00 GMT) calculado de forma causal:
    dentro de la ventana asiatica es el maximo/minimo acumulado hasta la
    barra actual; una vez cerrada la ventana, se mantiene (ffill) por el
    resto del dia hasta que comienza la ventana asiatica del dia siguiente."""
    high = df["high"]
    low = df["low"]
    day = pd.Series(df.index.normalize(), index=df.index)
    hour = df.index.hour
    asian_mask = (hour >= 0) & (hour < 6)

    asian_high_raw = high.where(asian_mask)
    asian_low_raw = low.where(asian_mask)

    asian_high_cummax = asian_high_raw.groupby(day).cummax()
    asian_low_cummin = asian_low_raw.groupby(day).cummin()

    asian_high = asian_high_cummax.groupby(day).ffill()
    asian_low = asian_low_cummin.groupby(day).ffill()

    return asian_high, asian_low, day


def indicators(df, buffer_atr, hold_bars, stop_atr, atr_len):
    atr = _atr(df, atr_len)
    asian_high, asian_low, day = _asian_range(df)

    breakout_level = asian_high + buffer_atr * atr
    stop_level = asian_high - stop_atr * atr

    hour = df.index.hour
    london_mask = pd.Series((hour >= 7) & (hour <= 12), index=df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "asian_high": asian_high,
            "asian_low": asian_low,
            "breakout_level": breakout_level,
            "stop_level": stop_level,
            "london_window": london_mask.astype(float),
            "close_minus_breakout": df["close"] - breakout_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, buffer_atr, hold_bars, stop_atr, atr_len):
    ind = indicators(df, buffer_atr, hold_bars, stop_atr, atr_len)
    atr = ind["atr"]
    asian_high = ind["asian_high"]
    breakout_level = ind["breakout_level"]
    close = df["close"]

    hour = df.index.hour
    day = pd.Series(df.index.normalize(), index=df.index)
    london_mask = pd.Series((hour >= 7) & (hour <= 12), index=df.index)

    valid = atr.notna() & asian_high.notna()
    raw_trigger = london_mask & valid & (close > breakout_level)

    trig_cumsum = raw_trigger.groupby(day).cumsum()
    first_trigger = raw_trigger & (trig_cumsum == 1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_day_val = None
    entry_asian_high_val = np.nan
    bars_held = 0

    first_trigger_arr = first_trigger.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    day_arr = day.to_numpy()
    hour_arr = hour

    for i in range(n):
        if in_position:
            bars_held += 1
            cur_atr = atr_arr[i]
            stop_hit = False
            if not np.isnan(cur_atr) and not np.isnan(entry_asian_high_val):
                stop_lvl = entry_asian_high_val - stop_atr * cur_atr
                stop_hit = close_arr[i] < stop_lvl

            time_exit = bars_held >= hold_bars
            day_changed = day_arr[i] != entry_day_val
            force_close = day_changed or (hour_arr[i] >= 21)

            if stop_hit or time_exit or force_close:
                exits.iloc[i] = True
                in_position = False
        else:
            if first_trigger_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_day_val = day_arr[i]
                entry_asian_high_val = asian_high.iloc[i]
                bars_held = 0

    return entries, exits