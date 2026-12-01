import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "media_periodo": (5, 20, "int"),
    "atr_periodo": (5, 30, "int"),
    "umbral_ext": (0.3, 2.0, "float"),
    "stop_mult": (0.5, 3.0, "float"),
    "lookback_min": (2, 10, "int"),
}


def indicators(df, media_periodo, atr_periodo, umbral_ext, stop_mult, lookback_min):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    sma_close = close.rolling(media_periodo, min_periods=media_periodo).mean()

    ext = (sma_close - close) / atr

    # minimo de las 'lookback_min' barras previas (no incluye la barra actual)
    min_prev = low.shift(1).rolling(lookback_min, min_periods=lookback_min).min()

    hour = pd.Series(df.index.hour, index=df.index)
    dayofweek = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(
        {
            "sma_close": sma_close,
            "atr": atr,
            "ext": ext,
            "min_prev": min_prev,
            "hour": hour,
            "dayofweek": dayofweek,
        },
        index=df.index,
    )
    return out


def generate_signals(df, media_periodo, atr_periodo, umbral_ext, stop_mult, lookback_min):
    ind = indicators(df, media_periodo, atr_periodo, umbral_ext, stop_mult, lookback_min)

    sma_close = ind["sma_close"]
    atr = ind["atr"]
    ext = ind["ext"]
    min_prev = ind["min_prev"]

    dow = df.index.dayofweek
    hour = df.index.hour

    day_ok = (dow == 3) | (dow == 4)          # jueves o viernes
    hour_ok = (hour >= 15) & (hour < 20)      # ventana de la tarde, deja al menos
                                               # una barra para el cierre forzoso 20:00
    ext_ok = (ext > umbral_ext).to_numpy()
    close_below = (df["close"] < min_prev).to_numpy()

    entries_raw = day_ok & hour_ok & ext_ok & close_below
    entries_raw = pd.Series(entries_raw, index=df.index).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    close_vals = df["close"].to_numpy()
    sma_vals = sma_close.to_numpy()
    hour_vals = hour

    n = len(df)
    for i in range(n):
        if in_position:
            c = close_vals[i]
            target = sma_vals[i]

            hit_target = (not math.isnan(target)) and c > target
            hit_time = hour_vals[i] >= 20
            hit_stop = (not math.isnan(entry_atr)) and c < (entry_price - stop_mult * entry_atr)

            if hit_target or hit_time or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
        else:
            if bool(entries_raw.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr.iloc[i]

    return entries, exits