import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),       # 0=lunes ... 4=viernes (miércoles=2 como valor típico)
    "hora_entrada": (0, 23, "int"),     # hora UTC de entrada
    "atr_n": (5, 30, "int"),            # periodo del ATR
    "filtro_rango": (2.0, 15.0, "float"),  # umbral rango_24h / ATR
    "hold_bars": (1, 10, "int"),        # barras que se mantiene la posición
}


def indicators(df, dia_entrada, hora_entrada, atr_n, filtro_rango, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR conocido hasta la barra anterior (evita cualquier ambigüedad de lookahead)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    # Rango de las últimas 24 barras YA CERRADAS (excluye la barra actual)
    session_high = high.rolling(window=24, min_periods=24).max()
    session_low = low.rolling(window=24, min_periods=24).min()
    prev_range = (session_high - session_low).shift(1)

    ratio = prev_range / atr_prev.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr_prev
    out["prev_range_24h"] = prev_range
    out["ratio_rango_atr"] = ratio
    out["dayofweek"] = df.index.dayofweek
    out["hour"] = df.index.hour
    return out


def generate_signals(df, dia_entrada, hora_entrada, atr_n, filtro_rango, hold_bars):
    ind = indicators(df, dia_entrada, hora_entrada, atr_n, filtro_rango, hold_bars)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    cond_time = (dow == dia_entrada) & (hour == hora_entrada)
    cond_filter = ind["ratio_rango_atr"] < filtro_rango

    entries = (cond_time & cond_filter).fillna(False).astype(bool)

    # Salida por tiempo: hold_bars barras después de cada entrada (causal, solo mira al pasado)
    exits_hold = entries.shift(hold_bars, fill_value=False)

    # Cierre incondicional al final de la sesión del día (hora 23 UTC de cada día calendario)
    exits_eod = hour == 23

    exits = (exits_hold | exits_eod).fillna(False).astype(bool)

    return entries, exits