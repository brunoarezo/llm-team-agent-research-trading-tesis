import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_entry": (0, 4, "int"),      # 0=lunes ... 4=viernes, codificado como weekday()
    "ma_n": (5, 60, "int"),          # periodo de la media móvil de estructura
    "range_max": (1.0, 5.0, "float"),# múltiplo máximo del rango reciente vs su mediana
    "hold_bars": (2, 24, "int"),     # barras de 4h a mantener la posición
    "stop_atr": (0.5, 5.0, "float"), # múltiplo de ATR para el stop
}

_RANGE_N = 14   # ventana fija para medir el rango reciente (no es parámetro libre)
_ATR_N = 14     # ventana fija del ATR
_MEDIAN_N = 100 # ventana fija de la mediana de referencia del rango


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, dow_entry, ma_n, range_max, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    roll_high = high.rolling(_RANGE_N, min_periods=_RANGE_N).max()
    roll_low = low.rolling(_RANGE_N, min_periods=_RANGE_N).min()
    roll_range = roll_high - roll_low
    median_range = roll_range.rolling(_MEDIAN_N, min_periods=_MEDIAN_N).median()

    tr = _true_range(df)
    atr = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx).astype(float)
    date_norm = pd.Series(idx.normalize(), index=idx)
    is_first_bar_of_day = (date_norm != date_norm.shift(1)).astype(float)

    out = pd.DataFrame(
        {
            "ma": ma,
            "roll_range": roll_range,
            "median_range": median_range,
            "range_ratio": roll_range / median_range,
            "atr": atr,
            "dow": dow,
            "is_first_bar_of_day": is_first_bar_of_day,
        },
        index=idx,
    )
    return out


def generate_signals(df, dow_entry, ma_n, range_max, hold_bars, stop_atr):
    ind = indicators(df, dow_entry, ma_n, range_max, hold_bars, stop_atr)
    close = df["close"]
    n = len(df)

    is_entry_dow = (ind["dow"] == float(dow_entry)) & (ind["is_first_bar_of_day"] > 0)
    ma_filter = close > ind["ma"]
    range_filter = ind["roll_range"] <= (range_max * ind["median_range"])

    raw_entries = (is_entry_dow & ma_filter & range_filter).fillna(False)

    close_arr = close.to_numpy()
    atr_arr = ind["atr"].to_numpy()
    raw_entries_arr = raw_entries.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            stop_price = entry_price - stop_atr * entry_atr
            hit_stop = (not np.isnan(stop_price)) and close_arr[i] <= stop_price
            hit_time = bars_since_entry >= hold_bars
            if hit_stop or hit_time:
                exits[i] = True
                in_position = False

        if (not in_position) and raw_entries_arr[i] and not np.isnan(atr_arr[i]):
            entries[i] = True
            in_position = True
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]
            bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits