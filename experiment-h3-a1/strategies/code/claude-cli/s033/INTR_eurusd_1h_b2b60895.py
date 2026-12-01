import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_londres": (5, 9, "int"),   # hora UTC de apertura de la sesión de Londres (centro ~7)
    "hora_inicio": (10, 14, "int"),  # hora UTC de inicio del solapamiento Londres-NY (centro ~12)
    "hora_fin": (15, 18, "int"),     # hora UTC de fin del solapamiento (centro ~16)
    "n_ma": (10, 40, "int"),         # periodo de la media móvil de tendencia intradía
}


def indicators(df, hora_londres, hora_inicio, hora_fin, n_ma):
    close = df["close"]
    hour = df.index.hour
    date = df.index.normalize()

    # Media móvil de tendencia sobre barras cerradas.
    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    # Precio de referencia: cierre de la barra de apertura de Londres, propagado
    # SOLO hacia adelante dentro del mismo día (no hay fuga: cada barra únicamente
    # conoce el cierre de una barra anterior o igual a ella dentro de su propio día).
    close_en_apertura_londres = close.where(hour == hora_londres)
    ref_londres = close_en_apertura_londres.groupby(date).transform("first")

    # Retorno acumulado desde la apertura de Londres hasta la barra actual.
    # Antes de la apertura de Londres del día en curso no hay retorno definido.
    cum_return_londres = (close / ref_londres) - 1.0
    cum_return_londres = cum_return_londres.where(hour >= hora_londres)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["cum_return_londres"] = cum_return_londres
    out["close_menos_ma"] = close - ma
    return out


def generate_signals(df, hora_londres, hora_inicio, hora_fin, n_ma):
    ind = indicators(df, hora_londres, hora_inicio, hora_fin, n_ma)
    close = df["close"]
    hour = df.index.hour
    ma = ind["ma"]
    cum_return_londres = ind["cum_return_londres"]

    # Ventana de solapamiento excluyendo la barra de entrada (para la salida por
    # ruptura de media, que se evalúa en barras posteriores a la de entrada).
    dentro_ventana_post_entrada = (hour > hora_inicio) & (hour <= hora_fin)

    # Entrada: primera barra completa tras el inicio del solapamiento, con
    # arrastre direccional desde la apertura de Londres y precio por encima
    # de su media móvil de tendencia.
    entries = (
        (hour == hora_inicio)
        & (cum_return_londres > 0)
        & (close > ma)
    )

    # Salida: cierre de la ventana de solapamiento, o antes si el precio
    # pierde la media móvil de tendencia mientras la posición sigue abierta.
    exits = (hour == hora_fin) | (dentro_ventana_post_entrada & (close < ma))

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits