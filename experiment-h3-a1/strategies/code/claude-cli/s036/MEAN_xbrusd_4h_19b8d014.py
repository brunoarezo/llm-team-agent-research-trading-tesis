import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (2, 6, "int"),        # nº de barras de 4h del viernes usadas para el retorno acumulado
    "n": (20, 120, "int"),     # ventana (en barras de 4h) para la volatilidad de referencia
    "q": (0.5, 3.0, "float"),  # nº de desviaciones típicas que debe superar la caída del viernes
    "p": (10, 80, "int"),      # periodo de la media móvil de tendencia (filtro anti-desplome)
}


def indicators(df, m, n, q, p):
    close = df["close"]

    # Retorno acumulado de las últimas m barras (causal: usa close actual vs close de hace m barras)
    cum_ret_m = close.pct_change(periods=m)

    # Volatilidad de referencia: desviación típica de los retornos de 4h de las últimas n barras
    ret_1 = close.pct_change()
    std_n = ret_1.rolling(window=n, min_periods=n).std()

    # Media móvil de tendencia
    sma_p = close.rolling(window=p, min_periods=p).mean()

    # Nivel de cierre del jueves, arrastrado hacia adelante solo con información pasada
    is_thursday = df.index.dayofweek == 3
    thursday_close = close.where(is_thursday).ffill()

    # Umbral de sobrerreacción (negativo)
    threshold = -q * std_n

    out = pd.DataFrame(index=df.index)
    out["cum_ret_m"] = cum_ret_m
    out["std_n"] = std_n
    out["threshold"] = threshold
    out["sma_p"] = sma_p
    out["thursday_close"] = thursday_close
    return out


def generate_signals(df, m, n, q, p):
    close = df["close"]
    ind = indicators(df, m, n, q, p)

    is_friday = df.index.dayofweek == 4
    is_tuesday = df.index.dayofweek == 1

    # Entrada: barra de viernes con caída acumulada de m barras que supera q desviaciones típicas,
    # pero con el cierre todavía por encima de su media móvil (se evita comprar en desplome estructural).
    overreaction = ind["cum_ret_m"] < ind["threshold"]
    trend_ok = close > ind["sma_p"]

    entries = is_friday & overreaction & trend_ok
    entries = entries.fillna(False)

    # Salida: al llegar al martes, o antes si el precio recupera el nivel del cierre del jueves.
    exit_by_time = is_tuesday
    exit_by_recovery = close > ind["thursday_close"]

    exits = exit_by_time | exit_by_recovery
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits