import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "periodo_media": (10, 40, "int"),     # ventana de la media móvil de referencia (idea: 20 barras)
    "periodo_atr": (5, 30, "int"),        # ventana del ATR (idea: 14 barras)
    "k_desviacion": (1.0, 4.0, "float"),  # desviaciones (en unidades de ATR) exigidas para considerar sobreextensión
    "mult_rango": (1.0, 3.0, "float"),    # rango verdadero de la barra vs ATR, para confirmar desplazamiento rápido
    "hold_max": (5, 60, "int"),           # barras máximas en posición antes de forzar la salida
}

# Ventana de sesión regular americana en horario UTC (aprox. 13:30-20:00 UTC,
# equivalente a 9:30-16:00 ET). Es una característica estructural de la idea
# (sesión regional), no un parámetro libre de optimización.
_SESSION_START_MIN = 13 * 60 + 30
_SESSION_END_MIN = 20 * 60


def _session_mask(df):
    minutos = df.index.hour * 60 + df.index.minute
    return (minutos >= _SESSION_START_MIN) & (minutos <= _SESSION_END_MIN)


def indicators(df, periodo_media, periodo_atr, k_desviacion, mult_rango, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    media = close.rolling(periodo_media, min_periods=periodo_media).mean()

    rango_verdadero = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = rango_verdadero.rolling(periodo_atr, min_periods=periodo_atr).mean()

    desviacion = (media - close) / atr
    ratio_rango = rango_verdadero / atr

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["atr"] = atr
    out["rango_verdadero"] = rango_verdadero
    out["desviacion"] = desviacion
    out["ratio_rango"] = ratio_rango
    out["en_sesion"] = _session_mask(df)

    return out


def generate_signals(df, periodo_media, periodo_atr, k_desviacion, mult_rango, hold_max):
    ind = indicators(df, periodo_media, periodo_atr, k_desviacion, mult_rango, hold_max)

    close = df["close"].to_numpy()
    media = ind["media"].to_numpy()
    desviacion = ind["desviacion"].to_numpy()
    ratio_rango = ind["ratio_rango"].to_numpy()
    en_sesion = ind["en_sesion"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    condicion_entrada = (
        en_sesion
        & (desviacion > k_desviacion)
        & (ratio_rango > mult_rango)
        & ~np.isnan(desviacion)
        & ~np.isnan(ratio_rango)
    )

    en_posicion = False
    barras_en_posicion = 0

    for t in range(n):
        if en_posicion:
            barras_en_posicion += 1
            precio_actual = close[t]
            media_actual = media[t]
            retorno_a_media = (not math.isnan(media_actual)) and (precio_actual >= media_actual)
            tiempo_agotado = barras_en_posicion >= hold_max

            if retorno_a_media or tiempo_agotado:
                exits[t] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if (not en_posicion) and condicion_entrada[t]:
            entries[t] = True
            en_posicion = True
            barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits