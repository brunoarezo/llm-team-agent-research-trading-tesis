import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),
    "caida_n": (2, 20, "int"),
    "caida_umbral": (0.005, 0.05, "float"),
    "hora_entrada": (16, 23, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, ma_n, caida_n, caida_umbral, hora_entrada, hold_bars):
    close = df["close"]

    # Media móvil larga: proxy de tendencia del dólar (evita operar en unwind)
    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    dist_sma = close / sma - 1.0

    # Retorno de las últimas caida_n barras: detecta colapsos recientes
    ret_caida = close.pct_change(periods=caida_n)

    # Hora de la barra (para ubicar el cierre de sesión americana)
    hour_of_day = pd.Series(df.index.hour, index=df.index)

    umbral_line = pd.Series(-caida_umbral, index=df.index)

    out = pd.DataFrame(
        {
            "sma": sma,
            "dist_sma": dist_sma,
            "ret_caida": ret_caida,
            "hour_of_day": hour_of_day,
            "umbral_line": umbral_line,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, caida_n, caida_umbral, hora_entrada, hold_bars):
    close = df["close"]

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    ret_caida = close.pct_change(periods=caida_n)
    hour_of_day = df.index.hour

    tendencia_alcista = close > sma
    sin_colapso = ret_caida > -caida_umbral
    hora_ok = hour_of_day == hora_entrada

    entries = tendencia_alcista & sin_colapso & hora_ok
    entries = entries.fillna(False).astype(bool)

    # Salida hold_bars barras después de la entrada (ya cruzado el rollover)
    exits = entries.shift(hold_bars)
    exits = exits.fillna(False).astype(bool)

    return entries, exits