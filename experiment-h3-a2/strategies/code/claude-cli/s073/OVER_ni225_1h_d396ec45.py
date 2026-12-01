import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (7, 10, "int"),
    "hora_cierre": (13, 16, "int"),
    "umbral_caida": (0.5, 5.0, "float"),
    "hold_bars": (1, 5, "int"),
}


def indicators(df, hora_apertura, hora_cierre, umbral_caida, hold_bars):
    idx = pd.DatetimeIndex(df.index)
    horas = idx.hour
    dia = idx.normalize()

    # Marcador de la barra de apertura de la sesión japonesa (hora fija y
    # conocida de antemano, no depende de ninguna barra futura).
    apertura_sesion = pd.Series(horas == hora_apertura, index=df.index)

    # Marcador de la barra de cierre de la sesión japonesa de contado (hora
    # fija y conocida de antemano). Es la última barra de 1h de la sesión.
    cierre_sesion = pd.Series(horas == hora_cierre, index=df.index)

    # Precio de referencia de apertura de la sesión: se toma el "open" de la
    # barra de apertura y se propaga hacia adelante SOLO dentro del mismo día
    # (ffill, nunca bfill). En cualquier barra t esto únicamente usa datos de
    # esa misma barra o de barras anteriores del mismo día, jamás barras
    # posteriores.
    precio_apertura_bruto = df["open"].where(apertura_sesion)
    referencia_apertura = precio_apertura_bruto.groupby(dia).ffill()

    # Retorno acumulado de la sesión japonesa hasta la barra actual (barra ya
    # cerrada), calculado únicamente con el precio de referencia (pasado) y
    # el cierre de la barra actual.
    retorno_sesion = (df["close"] - referencia_apertura) / referencia_apertura

    out = pd.DataFrame(index=df.index)
    out["apertura_sesion"] = apertura_sesion.astype(float)
    out["cierre_sesion"] = cierre_sesion.astype(float)
    out["referencia_apertura"] = referencia_apertura
    out["retorno_sesion"] = retorno_sesion
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, hora_apertura, hora_cierre, umbral_caida, hold_bars):
    ind = indicators(df, hora_apertura, hora_cierre, umbral_caida, hold_bars)

    umbral = umbral_caida / 100.0

    condicion_no_colapso = ind["retorno_sesion"] > -umbral
    tiene_referencia = ind["referencia_apertura"].notna()

    entries = (ind["cierre_sesion"] > 0) & condicion_no_colapso & tiene_referencia
    entries = entries.fillna(False)

    # Salida incondicional por tiempo: hold_bars barras después de la
    # entrada (es decir, tras la reapertura siguiente). shift(hold_bars) es
    # un simple retardo causal: exits[t] = entries[t - hold_bars].
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    entries = entries.astype(bool)

    return entries, exits