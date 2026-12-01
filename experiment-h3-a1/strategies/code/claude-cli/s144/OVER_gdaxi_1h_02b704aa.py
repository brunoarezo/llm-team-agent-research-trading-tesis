import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (10, 100, "int"),          # ventana de la SMA de tendencia de medio plazo
    "cash_close_hour": (14, 20, "int"),   # hora de la barra que coincide con el cierre del contado alemán
    "cash_open_hour": (6, 11, "int"),     # hora de la barra que coincide con la apertura del contado alemán
}


def indicators(df, trend_n, cash_close_hour, cash_open_hour):
    close = df["close"]

    # SMA causal: solo usa datos hasta la barra actual (min_periods evita
    # valores prematuros calculados con menos barras de las requeridas).
    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    # Distancia relativa del precio a su tendencia de medio plazo (continuo).
    price_vs_sma = (close / sma_trend) - 1.0

    # Componentes horarios derivados exclusivamente del índice de la propia
    # barra (no usan información de barras futuras).
    hour = pd.Series(df.index.hour, index=df.index).astype(float)
    dayofweek = pd.Series(df.index.dayofweek, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "price_vs_sma": price_vs_sma,
            "hour": hour,
            "dayofweek": dayofweek,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, cash_close_hour, cash_open_hour):
    ind = indicators(df, trend_n, cash_close_hour, cash_open_hour)
    close = df["close"]

    hour = df.index.hour
    dow = df.index.dayofweek  # lunes=0 ... domingo=6

    # Barra que coincide con el cierre del contado alemán (solo días hábiles).
    is_close_bar = (hour == cash_close_hour) & (dow <= 4)

    # Primera barra tras la apertura del contado alemán (solo días hábiles).
    is_open_bar = (hour == cash_open_hour) & (dow <= 4)

    # Régimen alcista de medio plazo: el hueco de apertura se interpreta
    # como prima cobrada, no pagada.
    bullish_regime = close > ind["sma_trend"]

    entries = pd.Series(is_close_bar, index=df.index) & bullish_regime.fillna(False)
    exits = pd.Series(is_open_bar, index=df.index)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits