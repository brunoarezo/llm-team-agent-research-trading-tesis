import pandas as pd
import numpy as np

# --- Horas fijas del cronograma semanal, no son parámetros optimizables ---
# Los definimos como constantes porque la idea de trading declara "hora
# declarada": un horario fijo de calendario, no un valor a ajustar. Al ser
# atributos de la propia marca de tiempo de la barra (día de la semana, hora),
# están disponibles en el instante en que la barra llega: no hay información
# futura involucrada.
HORA_ENTRADA = 0   # primera barra 4h del lunes (00:00)
HORA_SALIDA = 20   # última barra 4h del viernes (20:00), antes del cierre de fin de semana

PARAM_SPACE = {
    "n_tendencia": (10, 100, "int"),   # ventana de la SMA de tendencia larga
    "n_conf": (3, 20, "int"),          # barras cerradas para el retorno de confirmación
    "umbral_dd": (0.01, 0.10, "float"),  # caída acumulada máxima tolerada en la ventana de confirmación
}


def indicators(df, n_tendencia, n_conf, umbral_dd):
    close = df["close"]

    # Tendencia larga: SMA sobre barras cerradas (rolling estándar, sin center,
    # sin adelantar información).
    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    dist_tendencia = close - sma_tendencia

    # Confirmación: retorno acumulado de las últimas n_conf barras cerradas.
    cum_ret_conf = close.pct_change(periods=n_conf)

    # Marcas de calendario (0/1) usadas para disparar entrada/salida semanal.
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    primera_barra_lunes = ((dow == 0) & (hour == HORA_ENTRADA)).astype(float)
    ultima_barra_viernes = ((dow == 4) & (hour == HORA_SALIDA)).astype(float)

    out = pd.DataFrame(
        {
            "close": close,
            "sma_tendencia": sma_tendencia,
            "dist_tendencia": dist_tendencia,
            "cum_ret_conf": cum_ret_conf,
            "primera_barra_lunes": primera_barra_lunes,
            "ultima_barra_viernes": ultima_barra_viernes,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_tendencia, n_conf, umbral_dd):
    ind = indicators(df, n_tendencia, n_conf, umbral_dd)

    close = ind["close"]
    sma_tendencia = ind["sma_tendencia"]
    cum_ret_conf = ind["cum_ret_conf"]
    primera_barra_lunes = ind["primera_barra_lunes"] > 0.5
    ultima_barra_viernes = ind["ultima_barra_viernes"] > 0.5

    filtro_tendencia = close > sma_tendencia
    filtro_confirmacion = cum_ret_conf >= -umbral_dd

    entries = (primera_barra_lunes & filtro_tendencia & filtro_confirmacion).fillna(False)
    exits = ultima_barra_viernes.fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits