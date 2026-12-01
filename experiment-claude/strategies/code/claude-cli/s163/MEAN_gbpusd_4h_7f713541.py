import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (50, 250, "int"),      # longitud de la media móvil de tendencia
    "look_n": (10, 60, "int"),       # ventana para el máximo reciente / profundidad del retroceso
    "pull_min": (0.0, 1.0, "float"), # retroceso mínimo permitido, en unidades de ATR14
    "pull_max": (0.5, 3.0, "float"), # retroceso máximo permitido, en unidades de ATR14
    "hold_max": (5, 60, "int"),      # barras máximas en posición
}

# Ventanas fijas del filtro de volatilidad (no son grados de libertad de la tesis,
# solo la resolución con la que se mide la contracción de volatilidad).
_VOL_LEN = 10
_VOL_MEDIAN_WIN = 200
_ATR_LEN = 14


def indicators(df, ma_len, look_n, pull_min, pull_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media móvil de tendencia
    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    # ATR de 14 barras (fijo, tal como especifica la idea)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_LEN, min_periods=_ATR_LEN).mean()
    atr_safe = atr.replace(0.0, np.nan)

    # Máximo de las últimas look_n barras (incluye la barra actual, ya cerrada)
    roll_max = high.rolling(look_n, min_periods=look_n).max()

    # Retroceso desde ese máximo, en unidades de ATR
    pullback_atr = (roll_max - close) / atr_safe

    # Volatilidad realizada y su mediana histórica (causales, sin mirar al futuro)
    ret = close.pct_change()
    vol = ret.rolling(_VOL_LEN, min_periods=_VOL_LEN).std()
    vol_median = vol.rolling(_VOL_MEDIAN_WIN, min_periods=max(_VOL_LEN, 30)).median()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["roll_max"] = roll_max
    out["pullback_atr"] = pullback_atr
    out["vol"] = vol
    out["vol_median"] = vol_median
    out["uptrend"] = close > sma
    out["vol_contracted"] = vol < vol_median
    return out


def generate_signals(df, ma_len, look_n, pull_min, pull_max, hold_max):
    ind = indicators(df, ma_len, look_n, pull_min, pull_max, hold_max)

    close = df["close"]
    sma = ind["sma"]
    roll_max = ind["roll_max"]
    pullback = ind["pullback_atr"]

    shallow = (pullback >= pull_min) & (pullback <= pull_max)
    valid = sma.notna() & ind["vol_median"].notna() & pullback.notna()
    raw_entry = ind["uptrend"] & shallow & ind["vol_contracted"] & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_roll_max = np.nan
    bars_in_pos = 0

    raw_entry_vals = raw_entry.to_numpy()
    close_vals = close.to_numpy()
    sma_vals = sma.to_numpy()
    roll_max_vals = roll_max.to_numpy()

    for i in range(n):
        if not in_pos:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_pos = True
                entry_roll_max = roll_max_vals[i]
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            broke_out = close_vals[i] > entry_roll_max
            lost_trend = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            timed_out = bars_in_pos >= hold_max
            if broke_out or lost_trend or timed_out:
                exits.iloc[i] = True
                in_pos = False
                entry_roll_max = np.nan
                bars_in_pos = 0

    return entries, exits