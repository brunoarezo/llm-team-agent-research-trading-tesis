import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "vol_mult": (1.2, 4.0, "float"),
    "window_n": (5, 40, "int"),
    "atr_len": (5, 30, "int"),
    "drop_k": (0.5, 4.0, "float"),
}

# Sesión de contado de Tokio asumida en horas UTC (09:00-15:00 JST == 00:00-06:00 UTC).
# Constante estructural, no parámetro libre: define qué barras son "nocturnas".
_SESSION_START_H = 0
_SESSION_END_H = 6
# Techo de barras en posición (~10h en 30min), constante fija, no parámetro libre.
_MAX_BARS = 20


def indicators(df, lookback, vol_mult, window_n, atr_len, drop_k):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_safe = atr.replace(0.0, np.nan)

    # Media de volumen de las 'lookback' barras PREVIAS (shift(1) evita usar la barra actual).
    vol_ma = volume.rolling(lookback, min_periods=lookback).mean().shift(1)
    vol_ma_safe = vol_ma.replace(0.0, np.nan)
    activity_ratio = volume / vol_ma_safe

    # Máximo trailing (incluye la barra actual, no futuras) de las 'window_n' barras.
    roll_high = high.rolling(window_n, min_periods=window_n).max()
    drop = (close - roll_high) / atr_safe

    bar_range = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / bar_range

    out = pd.DataFrame(
        {
            "atr": atr,
            "activity_ratio": activity_ratio,
            "roll_high": roll_high,
            "drop": drop,
            "close_position": close_position,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, vol_mult, window_n, atr_len, drop_k):
    ind = indicators(df, lookback, vol_mult, window_n, atr_len, drop_k)

    hour = df.index.hour
    night_session = ~((hour >= _SESSION_START_H) & (hour < _SESSION_END_H))

    raw_entry = (
        night_session
        & (ind["activity_ratio"] > vol_mult)
        & (ind["drop"] < -drop_k)
        & (ind["close_position"] > 0.5)
    ).fillna(False)

    n = len(df)
    close_vals = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    ratio_vals = ind["activity_ratio"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    target_price = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                in_position = True
                bars_held = 0
                entry_price = close_vals[i]
                target_price = (
                    entry_price + (drop_k / 2.0) * atr_vals[i]
                    if not np.isnan(atr_vals[i])
                    else np.nan
                )
                entries[i] = True
        else:
            bars_held += 1
            recovered = (not np.isnan(target_price)) and (close_vals[i] >= target_price)
            ratio_faded = (
                i >= 1
                and not np.isnan(ratio_vals[i])
                and not np.isnan(ratio_vals[i - 1])
                and ratio_vals[i] < 1.0
                and ratio_vals[i - 1] < 1.0
            )
            timed_out = bars_held >= _MAX_BARS

            if recovered or ratio_faded or timed_out:
                exits[i] = True
                in_position = False
                target_price = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits