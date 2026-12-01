import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 20, "int"),
    "n_lookback": (5, 60, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 5.0, "float"),
    "atr_period": (5, 40, "int"),
}


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def _hour_grid(hora_entrada):
    # snapea la hora deseada a la rejilla de barras de 4h: 0,4,8,12,16,20
    return (int(round(hora_entrada / 4.0)) * 4) % 24


def _tuesday_stats(df, n_lookback):
    # estadisticas diarias (solo dias con barras, fines de semana quedan fuera)
    daily_close = df["close"].resample("1D").last()
    daily_low = df["low"].resample("1D").min()
    daily = pd.DataFrame({"close": daily_close, "low": daily_low}).dropna(how="all")

    # minimo movil de "n_lookback" dias de trading, calculado con datos ya cerrados
    roll_min_low = daily["low"].rolling(n_lookback, min_periods=n_lookback).min()

    # se desplaza un dia de trading: en la fila del miercoles queda el valor del martes
    prev_close = daily["close"].shift(1)
    prev_roll_min_low = roll_min_low.shift(1)

    day_key = df.index.normalize()
    prev_close_map = prev_close.reindex(day_key)
    prev_roll_min_low_map = prev_roll_min_low.reindex(day_key)
    prev_close_map.index = df.index
    prev_roll_min_low_map.index = df.index

    return prev_close_map, prev_roll_min_low_map


def indicators(df, hora_entrada, n_lookback, hold_bars, stop_atr, atr_period):
    atr = _atr(df, atr_period)
    tuesday_close, tuesday_lookback_min = _tuesday_stats(df, n_lookback)
    gap = tuesday_close - tuesday_lookback_min

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["tuesday_close"] = tuesday_close
    out["tuesday_lookback_min"] = tuesday_lookback_min
    out["close_vs_lookback_gap"] = gap
    out["hour"] = df.index.hour.astype(float)
    out["weekday"] = df.index.weekday.astype(float)
    return out


def generate_signals(df, hora_entrada, n_lookback, hold_bars, stop_atr, atr_period):
    atr = _atr(df, atr_period)
    hour_grid = _hour_grid(hora_entrada)

    weekday = df.index.weekday  # Monday=0 ... Wednesday=2, Thursday=3
    hour = df.index.hour

    tuesday_close, tuesday_lookback_min = _tuesday_stats(df, n_lookback)

    no_breakdown = tuesday_close >= tuesday_lookback_min
    raw_entry = (
        (weekday == 2)
        & (hour == hour_grid)
        & tuesday_lookback_min.notna()
        & no_breakdown
    )

    n = len(df)
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    atr_vals = atr.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    stop_price = -np.inf

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            hit_stop = lows[i] <= stop_price
            hit_time = bars_since_entry >= hold_bars
            if hit_stop or hit_time:
                exits[i] = True
                in_position = False

        if (not in_position) and raw_entry_vals[i] and not np.isnan(atr_vals[i]):
            entries[i] = True
            in_position = True
            bars_since_entry = 0
            stop_price = closes[i] - stop_atr * atr_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s