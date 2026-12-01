import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (2, 3, "int"),        # 2 = miercoles, 3 = jueves (weekday())
    "ma_n": (10, 80, "int"),             # SMA de filtro de regimen
    "hold_bars": (2, 20, "int"),         # barras (4h) que se mantiene la posicion
    "lookback_stop": (2, 20, "int"),     # barras previas para el stop de minimo
}


def _weekday_series(df):
    return pd.Series(df.index.weekday, index=df.index)


def indicators(df, dia_entrada, ma_n, hold_bars, lookback_stop):
    close = df["close"]

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    weekday = _weekday_series(df)
    is_target_day = (weekday == dia_entrada).astype(int)

    # minimo de las lookback_stop barras previas a la barra actual (no incluye la actual)
    prior_low = df["low"].shift(1).rolling(window=lookback_stop, min_periods=lookback_stop).min()

    regime_ok = (close > sma).astype(int)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["weekday"] = weekday
    out["is_target_day"] = is_target_day
    out["prior_low"] = prior_low
    out["regime_ok"] = regime_ok
    return out


def generate_signals(df, dia_entrada, ma_n, hold_bars, lookback_stop):
    close = df["close"]
    ind = indicators(df, dia_entrada, ma_n, hold_bars, lookback_stop)

    sma = ind["sma"]
    weekday = ind["weekday"]
    prior_low = ind["prior_low"]

    valid = sma.notna() & prior_low.notna()

    raw_entry = (weekday == dia_entrada) & (close > sma) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_stop_level = {}  # idx_pos -> stop price
    in_position = False
    bars_in_trade = 0
    current_stop = None

    idx = df.index
    close_vals = close.values
    raw_entry_vals = raw_entry.values
    prior_low_vals = prior_low.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                current_stop = prior_low_vals[i]
        else:
            bars_in_trade += 1
            hit_stop = close_vals[i] < current_stop
            time_exit = bars_in_trade >= hold_bars
            if hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False
                current_stop = None

    return entries, exits