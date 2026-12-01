import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (12, 23, "int"),
    "hora_salida": (0, 10, "int"),
    "caida_max": (0.2, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "ma_reg": (20, 100, "int"),
}


def indicators(df, hora_cierre, hora_salida, caida_max, atr_n, ma_reg):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # True Range / ATR (solo datos pasados)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # SMA de régimen
    sma = close.rolling(window=ma_reg, min_periods=ma_reg).mean()

    # Retorno acumulado de la sesión (desde la apertura de esa fecha hasta la barra actual)
    session_open = df.groupby(df.index.date)["open"].transform("first")
    session_return = close - session_open

    # Umbral de caída máxima permitida (en unidades de precio)
    umbral_caida = -caida_max * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma"] = sma
    out["session_return"] = session_return
    out["umbral_caida"] = umbral_caida
    return out


def generate_signals(df, hora_cierre, hora_salida, caida_max, atr_n, ma_reg):
    ind = indicators(df, hora_cierre, hora_salida, caida_max, atr_n, ma_reg)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_friday_close_bar = (dow == 4) & (hour == hora_cierre)
    is_monday_exit_bar = (dow == 0) & (hour == hora_salida)

    no_liquidacion_fuerte = ind["session_return"] > ind["umbral_caida"]
    estructura_demanda = df["close"] > ind["sma"]

    entries = is_friday_close_bar & no_liquidacion_fuerte & estructura_demanda
    exits = is_monday_exit_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits