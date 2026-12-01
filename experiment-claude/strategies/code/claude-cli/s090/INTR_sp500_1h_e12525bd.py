import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "umbral_cola": (0.15, 0.5, "float"),
    "hora_entrada": (13, 15, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, k, atr_n, umbral_cola, hora_entrada, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    hora = df.index.hour
    fecha = df.index.date
    fecha_ser = pd.Series(fecha, index=df.index)

    open_dia = df.groupby(fecha_ser)["open"].transform("first")
    retorno_sesion = (close - open_dia) / open_dia

    rango = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / rango

    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    extension_bajista = -retorno_sesion / (atr / open_dia)

    resultado = pd.DataFrame({
        "atr": atr,
        "retorno_sesion": retorno_sesion,
        "posicion_cierre": posicion_cierre,
        "extension_bajista_en_atr": extension_bajista,
        "es_hora_entrada": es_hora_entrada.astype(float),
    }, index=df.index)

    return resultado


def generate_signals(df, k, atr_n, umbral_cola, hora_entrada, stop_atr):
    ind = indicators(df, k, atr_n, umbral_cola, hora_entrada, stop_atr)

    atr = ind["atr"]
    retorno_sesion = ind["retorno_sesion"]
    posicion_cierre = ind["posicion_cierre"]
    es_hora_entrada = ind["es_hora_entrada"] > 0.5

    open_dia = df["open"].groupby(pd.Series(df.index.date, index=df.index)).transform("first")
    atr_frac = atr / open_dia

    extension_significativa = retorno_sesion < (-k * atr_frac)
    cola_vendedora = posicion_cierre < umbral_cola

    entries = es_hora_entrada & extension_significativa & cola_vendedora & atr.notna() & atr_frac.notna()
    entries = entries.fillna(False)

    hora_salida = (hora_entrada + 1) % 24
    hora_actual = df.index.hour
    es_hora_salida = pd.Series(hora_actual == hora_salida, index=df.index)

    close = df["close"]
    entry_price = close.where(entries).ffill()
    stop_nivel = entry_price - stop_atr * atr.where(entries).ffill()
    stop_tocado = close <= stop_nivel

    exits = (es_hora_salida | stop_tocado).fillna(False)
    exits = exits & (~entries)

    return entries, exits