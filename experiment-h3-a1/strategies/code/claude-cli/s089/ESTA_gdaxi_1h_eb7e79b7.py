import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre_eu": (14, 18, "int"),   # hora UTC del cierre de contado alemán (aprox 15:30-17:30 CET s/DST)
    "hora_apertura_eu": (5, 9, "int"),   # hora UTC de la apertura de contado alemana (aprox 07:00-09:00 CET s/DST)
    "ma_n": (50, 400, "int"),            # nº de barras de 1h para el filtro de tendencia (equivalente ~2-16 sesiones)
}


def indicators(df, hora_cierre_eu, hora_apertura_eu, ma_n):
    close = df["close"]

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    close_vs_sma = close - sma

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["close_vs_sma"] = close_vs_sma
    out["hour"] = hour
    out["is_close_bar"] = (hour == hora_cierre_eu).astype(int)
    out["is_open_bar"] = (hour == hora_apertura_eu).astype(int)

    return out


def generate_signals(df, hora_cierre_eu, hora_apertura_eu, ma_n):
    close = df["close"]
    hour = pd.Series(df.index.hour, index=df.index)

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    is_close_bar = hour == hora_cierre_eu
    is_open_bar = hour == hora_apertura_eu

    trend_filter = close > sma
    trend_filter = trend_filter.reindex(df.index).fillna(False)

    entries = is_close_bar & trend_filter
    exits = is_open_bar

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits