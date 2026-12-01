import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 6, "int"),      # día de la semana ISO: 0=lunes ... 4=viernes, 6=domingo
    "hora_entrada": (0, 22, "int"),    # hora de la barra de entrada (se ajusta a la reja de 2h)
    "n_ma": (5, 60, "int"),            # ventana de la media para el filtro de participación
    "hold_bars": (4, 60, "int"),       # barras a mantener la posición hasta la reapertura institucional
    "stop_atr": (0.5, 5.0, "float"),   # múltiplo de ATR para el stop de protección
}


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, dia_entrada, hora_entrada, n_ma, hold_bars, stop_atr):
    close = df["close"]

    # hora efectiva alineada a la reja de 2h (0,2,4,...,22)
    hora_ajustada = (hora_entrada // 2) * 2

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # media de participación calculada solo con información ya cerrada
    ma_participacion = close.shift(1).rolling(n_ma, min_periods=n_ma).mean()

    atr = _atr(df, 14)

    # ventana horaria/día que dispara el patrón (barra previa ya cerrada -> se evalúa en la barra actual)
    ventana_entrada = (dow == dia_entrada) & (hour == hora_ajustada)

    # precio de referencia de la última entrada disparada (forward-fill, sin usar el futuro)
    precio_entrada_ref = close.where(ventana_entrada).ffill()

    nivel_stop = precio_entrada_ref - stop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hour"] = hour
    out["ma_participacion"] = ma_participacion
    out["atr"] = atr
    out["ventana_entrada"] = ventana_entrada.astype(float)
    out["precio_entrada_ref"] = precio_entrada_ref
    out["nivel_stop"] = nivel_stop
    return out


def generate_signals(df, dia_entrada, hora_entrada, n_ma, hold_bars, stop_atr):
    close = df["close"]
    ind = indicators(df, dia_entrada, hora_entrada, n_ma, hold_bars, stop_atr)

    ventana_entrada = ind["ventana_entrada"].astype(bool)

    # filtro de participación: el cierre de la barra previa está por encima de la media de n_ma barras
    filtro_participacion = close.shift(1) > ind["ma_participacion"]

    entries = ventana_entrada & filtro_participacion
    entries = entries.fillna(False)

    # salida por tiempo: hold_bars barras después de la entrada (reapertura del flujo institucional)
    salida_por_tiempo = entries.shift(hold_bars).fillna(False).astype(bool)

    # salida por stop: el cierre cae por debajo de entrada - stop_atr * ATR(14)
    salida_por_stop = close < ind["nivel_stop"]
    salida_por_stop = salida_por_stop.fillna(False)

    exits = (salida_por_tiempo | salida_por_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits