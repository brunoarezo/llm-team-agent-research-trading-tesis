import pandas as pd
import numpy as np

PARAM_SPACE = {
    "down_n": (2, 6, "int"),
    "vol_win": (10, 40, "int"),
    "tick_mult": (0.4, 0.95, "float"),
    "drop_atr": (0.5, 3.0, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, down_n, vol_win, tick_mult, drop_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # racha de cierres consecutivos a la baja
    down_bar = (close < prev_close).astype(int)
    streak = down_bar.groupby((down_bar != down_bar.shift(1)).cumsum()).cumsum()
    down_streak = streak.where(down_bar == 1, 0)

    # volumen medio de las ultimas down_n barras vs volumen medio de vol_win barras
    vol_recent_mean = volume.rolling(down_n).mean()
    vol_base_mean = volume.rolling(vol_win).mean()
    vol_ratio = vol_recent_mean / vol_base_mean

    # ATR(14) causal
    prev_close_atr = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close_atr).abs(),
        (low - prev_close_atr).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    # retroceso acumulado desde el maximo movil de las ultimas vol_win barras (causal, incluye la barra actual)
    rolling_max = high.rolling(vol_win).max()
    drop_from_high = rolling_max - close
    drop_in_atr = drop_from_high / atr14

    # maximo de las ultimas down_n barras (para la salida)
    max_down_n = high.rolling(down_n).max()

    out = pd.DataFrame(index=df.index)
    out["down_streak"] = down_streak
    out["vol_ratio"] = vol_ratio
    out["drop_in_atr"] = drop_in_atr
    out["atr14"] = atr14
    out["max_down_n"] = max_down_n
    return out


def generate_signals(df, down_n, vol_win, tick_mult, drop_atr, hold_bars):
    close = df["close"]
    ind = indicators(df, down_n, vol_win, tick_mult, drop_atr, hold_bars)

    down_streak = ind["down_streak"]
    vol_ratio = ind["vol_ratio"]
    drop_in_atr = ind["drop_in_atr"]
    max_down_n = ind["max_down_n"]

    entries = (
        (down_streak >= down_n)
        & (vol_ratio < tick_mult)
        & (drop_in_atr > drop_atr)
    ).fillna(False)

    # salida por precio: cierre supera el maximo de las down_n barras del tramo de caida
    exit_price = (close > max_down_n.shift(1)).fillna(False)

    # salida por tiempo: hold_bars barras despues de cada entrada
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0
    entry_day = None

    day = df.index.normalize() if hasattr(df.index, "normalize") else None

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            time_exit = bars_held >= hold_bars
            day_change = False
            if day is not None and entry_day is not None:
                day_change = day[i] != entry_day and bars_held >= hold_bars
            if exit_price.iloc[i] or time_exit or day_change:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                entry_day = None
        elif entries.iloc[i]:
            in_position = True
            bars_held = 0
            if day is not None:
                entry_day = day[i]

    entries = entries & (~exits)

    return entries, exits