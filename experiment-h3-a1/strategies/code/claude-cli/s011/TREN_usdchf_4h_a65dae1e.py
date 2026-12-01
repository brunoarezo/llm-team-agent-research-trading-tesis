import pandas as pd
import numpy as np

PARAM_SPACE = {
    "L": (400, 1200, "int"),   # lookback en barras de 4h para el momentum de ~6 meses (30 barras/semana * 26 semanas ≈ 780)
    "M": (100, 400, "int"),    # ventana de la media móvil de confirmación de tendencia larga
}


def _weekly_marker(df):
    """Marca True en la primera barra de 4h de cada semana ISO, sin usar datos futuros."""
    idx = pd.DatetimeIndex(df.index)
    iso = idx.isocalendar()
    week_id = iso["year"].astype(str) + "-" + iso["week"].astype(str)
    week_id = pd.Series(week_id.values, index=df.index)
    prev_week_id = week_id.shift(1)
    marker = week_id != prev_week_id
    if len(marker) > 0:
        marker.iloc[0] = True
    return marker.astype(bool)


def indicators(df, L, M):
    close = df["close"]

    momentum = close - close.shift(L)
    ma = close.rolling(window=M, min_periods=M).mean()
    dist_to_ma = close - ma
    weekly_marker = _weekly_marker(df).astype(float)

    out = pd.DataFrame(
        {
            "momentum": momentum,
            "ma": ma,
            "dist_to_ma": dist_to_ma,
            "weekly_marker": weekly_marker,
        },
        index=df.index,
    )
    return out


def generate_signals(df, L, M):
    close = df["close"]

    weekly_marker = _weekly_marker(df)

    close_lag_L = close.shift(L)
    ma = close.rolling(window=M, min_periods=M).mean()

    trend_up = (close > close_lag_L) & (close > ma)
    trend_down = (close < close_lag_L) | (close < ma)

    entries = weekly_marker & trend_up
    exits = weekly_marker & trend_down

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits