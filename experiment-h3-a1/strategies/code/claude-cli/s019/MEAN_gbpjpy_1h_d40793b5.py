import pandas as pd
import numpy as np

# Ventana fija de baja liquidez: cierra siempre en la apertura de Londres
# (07:00 UTC). El inicio (cierre efectivo de Nueva York / roll horario) sí
# se deja como parámetro porque varía con el horario de verano de EE.UU.
_HORA_FIN_FIJA = 7

PARAM_SPACE = {
    "n_atr": (5, 40, "int"),
    "k_atr": (1.0, 3.0, "float"),
    "hold_bars": (3, 30, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "hora_ini": (18, 23, "int"),
}


def _ventana_baja_liquidez(horas, hora_ini, hora_fin):
    horas = np.asarray(horas)
    if hora_ini <= hora_fin:
        return (horas >= hora_ini) & (horas < hora_fin)
    # la franja cruza medianoche (caso habitual: cierre NY -> apertura Londres)
    return (horas >= hora_ini) | (horas < hora_fin)


def indicators(df, n_atr, k_atr, hold_bars, stop_atr, hora_ini):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # --- Rango verdadero y su media (ATR), calculados SOLO con barras ya
    # cerradas antes de la actual: rolling(n_atr) y luego shift(1) adicional
    # para que el valor en la barra i use datos hasta i-1 inclusive.
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(n_atr).mean().shift(1)

    # --- Desviación típica de los retornos logarítmicos, misma ventana
    # y mismo desplazamiento que el ATR (solo información pasada).
    log_ret = np.log(close / prev_close)
    ret_std = log_ret.rolling(n_atr).std().shift(1)

    # --- Propiedades de la barra actual (conocidas solo cuando cierra,
    # se usan para clasificar la barra que ya terminó, nunca para operar
    # dentro de ella misma: la entrada ocurre en la apertura siguiente).
    bar_range = high - low
    range_atr_ratio = bar_range / atr
    close_ret = log_ret
    close_position = np.where(bar_range > 0, (close - low) / bar_range, 0.5)
    close_position = pd.Series(close_position, index=df.index)
    mid_range = (high + low) / 2.0

    hora = df.index.hour
    en_ventana = pd.Series(
        _ventana_baja_liquidez(hora, hora_ini, _HORA_FIN_FIJA), index=df.index
    )

    es_barra_liquidacion = (
        (bar_range > k_atr * atr)
        & (close_ret < 0)
        & (close_position <= (1.0 / 3.0))
        & en_ventana
    )
    es_barra_liquidacion = es_barra_liquidacion.fillna(False)

    stop_level = low - stop_atr * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret_std": ret_std,
            "bar_range": bar_range,
            "range_atr_ratio": range_atr_ratio,
            "close_ret": close_ret,
            "close_position": close_position,
            "mid_range": mid_range,
            "hora": pd.Series(hora, index=df.index),
            "en_ventana_baja_liquidez": en_ventana,
            "stop_level": stop_level,
            "es_barra_liquidacion": es_barra_liquidacion,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, k_atr, hold_bars, stop_atr, hora_ini):
    ind = indicators(df, n_atr, k_atr, hold_bars, stop_atr, hora_ini)

    liquidacion = ind["es_barra_liquidacion"].to_numpy()
    mid_range = ind["mid_range"].to_numpy()
    atr = ind["atr"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0
    objetivo = np.nan
    stop_precio = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = False
            c = close[i]
            if not np.isnan(c):
                if c >= objetivo:
                    salir = True
                elif barras_en_posicion >= hold_bars:
                    salir = True
                elif c < stop_precio:
                    salir = True
            if salir:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
                objetivo = np.nan
                stop_precio = np.nan
            continue

        # No hay posición abierta: entrar si la barra ANTERIOR fue de
        # liquidación (entrada en la apertura de la barra siguiente).
        if i >= 1 and liquidacion[i - 1]:
            idx_liq = i - 1
            if not np.isnan(atr[idx_liq]) and not np.isnan(mid_range[idx_liq]):
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
                objetivo = mid_range[idx_liq]
                stop_precio = low[idx_liq] - stop_atr * atr[idx_liq]

    entradas = pd.Series(entries, index=df.index)
    salidas = pd.Series(exits, index=df.index)
    return entradas, salidas