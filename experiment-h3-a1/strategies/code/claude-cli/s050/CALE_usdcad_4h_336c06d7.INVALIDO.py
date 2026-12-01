import pandas as pd
import numpy as np

PARAM_SPACE = {
    "weekday_bitmask": (1, 31, "int"),   # bits 0..4 = lunes..viernes activos para el disparo de flujo corporativo
    "ma_period": (10, 50, "int"),        # media móvil de N barras que define el sesgo direccional del flujo
    "range_mult": (0.5, 3.0, "float"),   # r: rango máximo (en ATR) de la barra previa para evitar choques macro
    "stop_mult": (0.5, 3.0, "float"),    # s: distancia del stop en múltiplos de ATR(20) desde la entrada
    "max_hold_bars": (2, 12, "int"),     # H: máximo de barras de 4h en posición antes de forzar la salida
}


def indicators(df, weekday_bitmask, ma_period, range_mult, stop_mult, max_hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_period, min_periods=ma_period).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    prev_ma = ma.shift(1)
    prev_range = (high - low).shift(1)
    prev_atr = atr20.shift(1)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    weekday_selected = ((weekday_bitmask >> dow) & 1).astype(bool)
    range_ok = prev_range <= (range_mult * prev_atr)
    bias_ok = prev_close < prev_ma
    stop_distance = stop_mult * atr20

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr20"] = atr20
    out["prev_close"] = prev_close
    out["prev_ma"] = prev_ma
    out["prev_range"] = prev_range
    out["prev_atr"] = prev_atr
    out["dow"] = dow
    out["hour"] = hour
    out["weekday_selected"] = weekday_selected
    out["range_ok"] = range_ok
    out["bias_ok"] = bias_ok
    out["stop_distance"] = stop_distance
    out["max_hold_bars"] = float(max_hold_bars)
    return out


def generate_signals(df, weekday_bitmask, ma_period, range_mult, stop_mult, max_hold_bars):
    ind = indicators(df, weekday_bitmask, ma_period, range_mult, stop_mult, max_hold_bars)
    close = df["close"]

    entry_window = ind["hour"] == 8
    exit_hour_flag = ind["hour"] == 20

    raw_entry = (
        entry_window
        & ind["weekday_selected"]
        & ind["bias_ok"]
        & ind["range_ok"]
        & ind["prev_ma"].notna()
        & ind["prev_atr"].notna()
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    prev_atr_vals = ind["prev_atr"].values
    exit_hour_vals = exit_hour_flag.values
    raw_entry_vals = raw_entry.values
    dates = df.index.date

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_day = None
    bars_held = 0

    for i in range(n):
        exited_this_bar = False

        if in_position:
            bars_held += 1
            price_now = close_vals[i]

            stop_hit = (
                not np.isnan(entry_atr)
                and price_now <= (entry_price - stop_mult * entry_atr)
            )
            time_exit = (dates[i] != entry_day) or bool(exit_hour_vals[i])
            hold_exceeded = bars_held >= max_hold_bars

            if stop_hit or time_exit or hold_exceeded:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_day = None
                bars_held = 0
                exited_this_bar = True

        if (not in_position) and (not exited_this_bar) and raw_entry_vals[i]:
            entries[i] = True
            in_position = True
            entry_price = close_vals[i]
            entry_atr = prev_atr_vals[i]
            entry_day = dates[i]
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits