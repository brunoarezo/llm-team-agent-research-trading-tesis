import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "tick_pct": (10, 50, "int"),
    "drop_mult": (0.3, 2.0, "float"),
    "ma_len": (10, 120, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, tick_pct, drop_mult, ma_len, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # ATR(20) clásico, solo con datos pasados y la barra actual (ya cerrada)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(20, min_periods=20).mean()

    # Media móvil de referencia
    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    # Variación absoluta de precio de la barra (en unidades de precio, no %)
    price_change = close - prev_close

    # Percentil de volumen de tics dentro de la misma hora-del-día, calculado
    # en expansión (solo con observaciones pasadas y la actual de ese grupo),
    # nunca con toda la muestra ni con datos futuros.
    hour_of_day = pd.Series(df.index.hour, index=df.index)
    vol_pct_rank = (
        volume.groupby(hour_of_day, group_keys=False)
        .apply(lambda s: s.expanding(min_periods=5).rank(pct=True))
        .sort_index()
    )

    low_activity = vol_pct_rank <= (tick_pct / 100.0)
    big_drop = (price_change < 0) & (price_change.abs() > (drop_mult * atr))
    below_ma = close < ma

    out = pd.DataFrame(
        {
            "atr": atr,
            "ma": ma,
            "price_change": price_change,
            "vol_pct_rank": vol_pct_rank,
            "low_activity": low_activity.astype(float),
            "big_drop": big_drop.astype(float),
            "below_ma": below_ma.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, tick_pct, drop_mult, ma_len, hold_bars):
    close = df["close"]
    ind = indicators(df, tick_pct, drop_mult, ma_len, hold_bars)

    setup = (
        (ind["low_activity"] > 0)
        & (ind["big_drop"] > 0)
        & (ind["below_ma"] > 0)
    )
    setup = setup.fillna(False)

    # La entrada se ejecuta en la apertura de la barra siguiente al cierre
    # de la barra que cumple la condición.
    entries_raw = setup.shift(1).fillna(False).astype(bool)

    ma = ind["ma"]
    n = len(df)
    exits = pd.Series(False, index=df.index)
    entries = pd.Series(False, index=df.index)

    in_pos = False
    bars_held = 0

    close_vals = close.values
    ma_vals = ma.values
    entry_vals = entries_raw.values

    for i in range(n):
        if in_pos:
            bars_held += 1
            above_ma = (not math.isnan(ma_vals[i])) and (close_vals[i] > ma_vals[i])
            if above_ma or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_pos = False
                bars_held = 0
                continue

        if (not in_pos) and entry_vals[i]:
            entries.iloc[i] = True
            in_pos = True
            bars_held = 0

    return entries, exits