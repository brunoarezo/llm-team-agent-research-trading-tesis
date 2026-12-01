import pandas as pd
import numpy as np
import math

# --- Parámetros fijos internos (no se exponen para respetar el máximo de 5 libres) ---
# ATR_LEN: longitud de ATR para medir la caída y el stop. 30 barras de 2h (~1-1.5 semanas
# de sesión regular) es un punto medio razonable dentro del rango sugerido [20,30,50,60].
_ATR_LEN = 30
# STOP_ATR: múltiplo de ATR para el stop de salida anticipada. 3.0 es el punto medio del
# rango sugerido [2.0,3.0,4.0,5.0]: suficientemente ancho para no saltar por ruido intradía
# pero capaz de frenar una ruptura real del nivel tras el hueco.
_STOP_ATR = 3.0

PARAM_SPACE = {
    "drop_bars": (2, 8, "int"),
    "drop_atr": (1.0, 2.5, "float"),
    "close_loc_max": (0.2, 0.5, "float"),
    "regime_ma": (100, 400, "int"),
    "hold_bars": (1, 4, "int"),
}


def indicators(df, drop_bars, drop_atr, close_loc_max, regime_ma, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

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

    # Caída desde el máximo de las últimas `drop_bars` barras (incluye la actual) hasta el cierre.
    roll_max = high.rolling(drop_bars, min_periods=drop_bars).max()
    drop = roll_max - close
    drop_thresh = drop_atr * atr

    # Filtro de régimen: media móvil larga.
    sma_regime = close.rolling(regime_ma, min_periods=regime_ma).mean()

    # Agrupación por sesión (día calendario) usando solo información hasta la barra actual
    # (cummax/cummin causales dentro del día).
    day = pd.Series(df.index.date, index=df.index)
    day_cummax = high.groupby(day).cummax()
    day_cummin = low.groupby(day).cummin()
    day_range = (day_cummax - day_cummin).replace(0.0, np.nan)
    close_loc = (close - day_cummin) / day_range

    # Detección de la última barra de la sesión regular usando la hora del día: la hora de
    # cierre de la sesión es un dato estructural del calendario (conocido de antemano, no una
    # observación futura de precio), no una fuga de información sobre retornos posteriores.
    times = pd.Series(df.index.time, index=df.index)
    last_time_of_day = times.max()
    is_last_bar = times == last_time_of_day

    entry_raw = (
        is_last_bar
        & (drop >= drop_thresh)
        & (close_loc <= close_loc_max)
        & (close > sma_regime)
    )

    out = pd.DataFrame(
        {
            "atr": atr,
            "drop": drop,
            "drop_thresh": drop_thresh,
            "close_loc": close_loc,
            "sma_regime": sma_regime,
            "is_last_bar": is_last_bar.astype(float),
            "entry_raw": entry_raw.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_bars, drop_atr, close_loc_max, regime_ma, hold_bars):
    ind = indicators(df, drop_bars, drop_atr, close_loc_max, regime_ma, hold_bars)
    entry_raw = ind["entry_raw"].fillna(0.0).astype(bool)
    atr = ind["atr"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            c = close.iloc[i]
            if not math.isnan(stop_price) and c < stop_price:
                exits.iloc[i] = True
                in_position = False
                continue
            if bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                continue
        else:
            a = atr.iloc[i]
            if entry_raw.iloc[i] and not pd.isna(a):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                stop_price = close.iloc[i] - _STOP_ATR * a

    return entries, exits