import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "channel": (10, 80, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "trail_atr": (1.0, 5.0, "float"),
    "exit_lookback": (3, 20, "int"),
    "max_hold": (6, 72, "int"),
}


def indicators(df, channel, vol_mult, trail_atr, exit_lookback, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True range de la barra actual (solo con datos de la propia barra y el cierre previo)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR de referencia: media de TR de las `channel` barras ANTERIORES (sin incluir la actual)
    atr_ref = tr.shift(1).rolling(channel, min_periods=channel).mean()

    # Máximo de cierre de las `channel` barras previas (el canal a romper)
    prior_high = prev_close.rolling(channel, min_periods=channel).max()

    # Volumen de tics promedio de las `channel` barras previas
    vol_avg = volume.shift(1).rolling(channel, min_periods=channel).mean()

    # Mínimo de cierre/low de las últimas `exit_lookback` barras previas (salida por ruptura del canal bajo)
    exit_low = low.shift(1).rolling(exit_lookback, min_periods=exit_lookback).min()

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_ref": atr_ref,
            "prior_channel_high": prior_high,
            "vol_avg_ref": vol_avg,
            "exit_low": exit_low,
            "volume": volume,
        },
        index=df.index,
    )
    return out


def generate_signals(df, channel, vol_mult, trail_atr, exit_lookback, max_hold):
    close = df["close"]
    ind = indicators(df, channel, vol_mult, trail_atr, exit_lookback, max_hold)

    tr = ind["true_range"]
    atr_ref = ind["atr_ref"]
    prior_high = ind["prior_channel_high"]
    vol_avg = ind["vol_avg_ref"]
    exit_low = ind["exit_low"]
    volume = ind["volume"]

    # Condición de ruptura confirmada por participación: precio, actividad y expansión de rango
    breakout = (
        (close > prior_high)
        & (volume > vol_mult * vol_avg)
        & (tr > atr_ref)
        & prior_high.notna()
        & vol_avg.notna()
        & atr_ref.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_i = -1
    highest_close = -math.inf

    close_vals = close.values
    atr_vals = atr_ref.values
    exit_low_vals = exit_low.values
    breakout_vals = breakout.values

    for i in range(n):
        if in_pos:
            c = close_vals[i]
            if c > highest_close:
                highest_close = c

            a = atr_vals[i]
            el = exit_low_vals[i]
            bars_held = i - entry_i

            trail_hit = (not np.isnan(a)) and (c <= highest_close - trail_atr * a)
            channel_hit = (not np.isnan(el)) and (c < el)
            time_hit = bars_held >= max_hold

            if trail_hit or channel_hit or time_hit:
                exits.iloc[i] = True
                in_pos = False
                entry_i = -1
                highest_close = -math.inf
        else:
            if breakout_vals[i]:
                entries.iloc[i] = True
                in_pos = True
                entry_i = i
                highest_close = close_vals[i]

    return entries, exits