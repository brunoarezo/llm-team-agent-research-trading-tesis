import numpy as np
import pandas as pd

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),      # 0=lunes ... 4=viernes, centrado en 2=miercoles
    "entry_hour": (0, 23, "int"),    # hora de la barra de 4h que dispara la entrada
    "trend_ma": (5, 60, "int"),      # periodo de la media de tendencia
    "hold_bars": (2, 24, "int"),     # barras de 4h que se mantiene la posicion
}


def indicators(df, entry_dow, entry_hour, trend_ma, hold_bars):
    close = df["close"]

    # Media de tendencia: solo usa barras pasadas y la actual.
    trend_ma_series = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    dist_to_trend = close - trend_ma_series

    return pd.DataFrame(
        {
            "trend_ma": trend_ma_series,
            "dist_to_trend": dist_to_trend,
            "dow": dow,
            "hour": hour,
        },
        index=df.index,
    )


def generate_signals(df, entry_dow, entry_hour, trend_ma, hold_bars):
    close = df["close"]

    trend_ma_series = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_entry_slot = (dow == entry_dow) & (hour == entry_hour)
    above_trend = close > trend_ma_series  # NaN -> False, no hace falta fillna

    entries = (is_entry_slot & above_trend).fillna(False)

    # Salida: hold_bars barras despues de cada entrada.
    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_idx = entry_idx + hold_bars
    exit_idx = exit_idx[exit_idx < n]
    exits.iloc[exit_idx] = True

    return entries, exits