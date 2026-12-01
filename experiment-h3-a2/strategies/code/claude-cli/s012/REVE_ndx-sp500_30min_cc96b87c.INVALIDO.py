import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Reversión del spread intradía NDX vs SP500 tras dislocación de una sesión
# ---------------------------------------------------------------------------
# r_i(t)   = close(t) / close(primera barra 30min de la sesión de hoy) - 1
# spread(t)= r_ndx(t) - r_sp500(t)
# s(t)     = std de spread(t) en el MISMO minuto de sesión, tomado de las
#            `ventana_sesiones` sesiones anteriores COMPLETAS (nunca la de hoy)
#
# Zonas (usando umbral_entrada = c, umbral_salida = f):
#   zona_larga  -> spread < -c*s   (ndx barato relativo -> largo spread)
#   zona_corta  -> spread >  c*s   (ndx caro relativo   -> corto spread)
#   zona_neutra -> |spread| < f*s
#
# Las salidas se definen como "neutra O ya en la zona contraria", de modo que
# si el spread salta directamente de una zona extrema a la otra en una sola
# barra (sin pasar visiblemente por la zona neutra), la salida de la posición
# abierta se emite EN LA MISMA BARRA que la entrada contraria, nunca después.
# Esto resuelve el giro de una barra que antes se perdía.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana_sesiones": (20, 120, "int"),    # nº de sesiones previas para estimar s (centro ~60)
    "umbral_entrada": (0.5, 3.0, "float"),   # c: múltiplo de s para abrir (centro ~1.5)
    "umbral_salida": (0.1, 0.6, "float"),    # f: múltiplo de s para cerrar por neutralidad (centro ~0.3)
}

_WINDOW_START_MIN = 15 * 60 + 30   # 15:30 UTC
_WINDOW_END_MIN = 21 * 60          # 21:00 UTC (cierre de la barra 20:30-21:00)


def _prep(df_a, df_b):
    """Alinea ambos marcos por índice común y los ordena cronológicamente."""
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx].sort_index()
    b = df_b.loc[idx].sort_index()
    return a, b, idx


def _minute_of_day(idx):
    return idx.hour * 60 + idx.minute


def _sesion_return(close, day_key):
    apertura = close.groupby(day_key).transform("first")
    return close / apertura - 1.0


def _spread_std(spread, minuto, ventana_sesiones):
    # Para cada punto de sesión (mismo minuto del día), std de las
    # `ventana_sesiones` observaciones anteriores completas, excluyendo hoy.
    grp = spread.groupby(minuto)
    s = grp.transform(
        lambda x: x.shift(1).rolling(ventana_sesiones, min_periods=ventana_sesiones).std()
    )
    return s


def indicators(df_a, df_b, ventana_sesiones, umbral_entrada, umbral_salida):
    a, b, idx = _prep(df_a, df_b)

    day_key = idx.normalize()
    minuto = _minute_of_day(idx)

    r_a = _sesion_return(a["close"], day_key)
    r_b = _sesion_return(b["close"], day_key)
    spread = r_a - r_b

    s = _spread_std(spread, minuto, ventana_sesiones)

    window_mask = (minuto >= _WINDOW_START_MIN) & (minuto <= _WINDOW_END_MIN)
    forced_exit_mask = minuto == _WINDOW_END_MIN

    zona_larga = spread < -umbral_entrada * s
    zona_corta = spread > umbral_entrada * s
    zona_neutra = spread.abs() < umbral_salida * s

    out = pd.DataFrame(index=idx)
    out["r_ndx"] = r_a
    out["r_sp500"] = r_b
    out["spread"] = spread
    out["s"] = s
    out["zscore"] = spread / s
    out["en_ventana"] = window_mask
    out["barra_forzosa"] = forced_exit_mask
    out["zona_larga"] = zona_larga.fillna(False)
    out["zona_corta"] = zona_corta.fillna(False)
    out["zona_neutra"] = zona_neutra.fillna(False)
    return out


def generate_signals(df_a, df_b, ventana_sesiones, umbral_entrada, umbral_salida):
    ind = indicators(df_a, df_b, ventana_sesiones, umbral_entrada, umbral_salida)

    window_mask = ind["en_ventana"]
    forced_exit_mask = ind["barra_forzosa"]
    entry_mask = window_mask & (~forced_exit_mask)

    zona_larga = ind["zona_larga"]
    zona_corta = ind["zona_corta"]
    zona_neutra = ind["zona_neutra"]

    # Entradas: solo dentro de la ventana horaria y nunca en la barra de cierre forzoso.
    entradas_largo = entry_mask & zona_larga
    entradas_corto = entry_mask & zona_corta

    # Salidas: neutralidad, giro directo a la zona contraria, o barra de cierre forzoso.
    # Incluir zona_corta en la salida_largo (y zona_larga en salida_corto) garantiza que
    # si el spread salta de una zona extrema a la otra en una sola barra, la salida de
    # la posición abierta se emite en la MISMA barra que la entrada contraria.
    salidas_largo = (window_mask & (zona_neutra | zona_corta)) | forced_exit_mask
    salidas_corto = (window_mask & (zona_neutra | zona_larga)) | forced_exit_mask

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto