import pandas as pd
import numpy as np

# Ruptura de rango de compresión con expansión de actividad (USDJPY 4h)
#
# Tesis: el precio se comprime contra una barrera de órdenes institucional
# (exportadores/aseguradoras/MoF). Cuando la barrera se agota, el precio
# rompe con continuación porque los que estaban cortos de la dirección
# deben cubrir. El filtro clave no es solo "rompe el rango" sino que la
# ruptura venga acompañada de expansión de actividad (volumen de tics),
# que mide urgencia (cuántas veces se re-cotizó), no tamaño.
#
# Todo se evalúa sobre la barra de 4h cerrada, sin remuestreos ni parámetros
# de calendario (hora/día), a diferencia de los patrones vetados por lo
# aprendido (fixing intradía, momentum semanal remuestreado en 4h).

PARAM_SPACE = {
    "range_n": (10, 30, "int"),      # barras usadas para medir la compresión previa
    "atr_n": (5, 30, "int"),         # barras para el ATR de referencia
    "comp_mult": (0.5, 3.0, "float"),# umbral de compresión: rango_previo < comp_mult * ATR
    "vol_mult": (1.0, 3.5, "float"), # umbral de expansión de actividad (volumen de tics)
    "exit_n": (5, 30, "int"),        # canal de salida por trailing (mínimo de cierres)
}


def indicators(df, range_n, atr_n, comp_mult, vol_mult, exit_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True range / ATR clásico, usando solo datos hasta la barra actual.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Rango de compresión: máximo/mínimo de las range_n barras PREVIAS a la
    # actual (shift(1) para excluir la barra en curso y evitar que el close
    # de la propia barra de ruptura quede "atrapado" dentro de su propio
    # máximo, lo que haría imposible el breakout).
    range_high = high.rolling(range_n, min_periods=range_n).max().shift(1)
    range_low = low.rolling(range_n, min_periods=range_n).min().shift(1)
    range_width = range_high - range_low

    comp_threshold = comp_mult * atr

    # Volumen de tics medio de las range_n barras previas (misma ventana
    # excluyendo la barra actual) y su umbral de expansión.
    vol_ma = volume.rolling(range_n, min_periods=range_n).mean().shift(1)
    vol_threshold = vol_mult * vol_ma

    # Canal de salida: mínimo de los exit_n cierres previos (excluyendo el
    # cierre actual).
    exit_low = close.rolling(exit_n, min_periods=exit_n).min().shift(1)

    out = pd.DataFrame(
        {
            "atr": atr,
            "range_high": range_high,
            "range_low": range_low,
            "range_width": range_width,
            "comp_threshold": comp_threshold,
            "vol_ma": vol_ma,
            "vol_threshold": vol_threshold,
            "exit_low": exit_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, range_n, atr_n, comp_mult, vol_mult, exit_n):
    ind = indicators(df, range_n, atr_n, comp_mult, vol_mult, exit_n)

    close = df["close"]
    volume = df["volume"]

    # Compresión confirmada: el rango de las barras previas es estrecho
    # respecto al ATR.
    compression = ind["range_width"] < ind["comp_threshold"]

    # Ruptura al alza: el cierre actual supera el máximo del rango previo
    # (rango que NO incluye la barra actual, por eso puede romperse).
    breakout = close > ind["range_high"]

    # Expansión de actividad: el volumen de tics de la barra de ruptura
    # supera claramente la media de actividad durante la compresión.
    vol_expansion = volume > ind["vol_threshold"]

    entries = (compression & breakout & vol_expansion).fillna(False)

    # Salida 1: trailing por canal — el cierre cae por debajo del mínimo
    # de los exit_n cierres previos.
    exit_channel = close < ind["exit_low"]

    # Salida 2: falso quiebre invalidado — el cierre vuelve por debajo del
    # máximo del rango de compresión que se rompió. Se recuerda el nivel
    # roto en cada entrada y se mantiene (forward-fill) hasta la siguiente
    # entrada, sin usar información futura (solo valores ya calculados con
    # datos pasados).
    broken_level = ind["range_high"].where(entries)
    active_level = broken_level.ffill()
    exit_invalid = close < active_level

    exits = (exit_channel | exit_invalid).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits