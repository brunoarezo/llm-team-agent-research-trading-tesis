import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "margen_vwap": (0.0, 0.01, "float"),
    "hold_bars": (1, 6, "int"),
}

# Horas (en la hora local de las barras) que delimitan la sesion de contado
# americana para barras de 1h: la barra que abre a las 09:00 es la primera
# barra de la sesion (reapertura) y la barra que abre a las 15:00 (cierra a
# las 16:00) es la ultima barra de la sesion (cierre). Son constantes
# estructurales que definen que es "la sesion", no un parametro a optimizar.
SESSION_START_HOUR = 9
SESSION_END_HOUR = 15


def _session_fields(df):
    idx = df.index
    hour = idx.hour

    # La sesion a la que pertenece cada barra se determina SOLO con la marca
    # de tiempo de esa misma barra (su propia hora/fecha), nunca comparando
    # con la barra siguiente. Esto evita el uso de datos futuros que tenia
    # el intento anterior (identificar la "ultima barra" mirando hacia
    # adelante).
    en_sesion = pd.Series((hour >= SESSION_START_HOUR) & (hour <= SESSION_END_HOUR), index=idx)
    fecha_sesion = pd.Series(idx.date, index=idx).where(en_sesion)

    close = df["close"].astype(float)
    volume = df["volume"].astype(float)
    pv = close * volume

    # cumsum() dentro de cada grupo (dia de sesion) es estrictamente causal:
    # el valor en la fila i solo usa filas del mismo dia con posicion <= i.
    # Al llegar a la ultima barra de la sesion, ese acumulado coincide con
    # el vwap de la sesion completa, pero en ningun momento se usa
    # informacion de barras posteriores a la actual.
    cum_pv = pv.groupby(fecha_sesion).cumsum()
    cum_vol = volume.groupby(fecha_sesion).cumsum()
    vwap_running = cum_pv / cum_vol.replace(0.0, np.nan)

    # posicion (1, 2, 3, ...) de la barra dentro de su sesion de contado,
    # tambien construida solo con cumsum causal.
    posicion_en_sesion = en_sesion.astype(float).groupby(fecha_sesion).cumsum()
    posicion_en_sesion = posicion_en_sesion.where(en_sesion, 0.0)

    es_cierre_sesion = en_sesion & (hour == SESSION_END_HOUR)
    es_reapertura = en_sesion & (hour == SESSION_START_HOUR)

    ratio_close_vwap = close / vwap_running - 1.0

    return {
        "en_sesion": en_sesion,
        "vwap_running": vwap_running,
        "ratio_close_vwap": ratio_close_vwap,
        "posicion_en_sesion": posicion_en_sesion,
        "es_cierre_sesion": es_cierre_sesion,
        "es_reapertura": es_reapertura,
    }


def indicators(df, margen_vwap, hold_bars):
    f = _session_fields(df)

    out = pd.DataFrame(index=df.index)
    out["vwap_running"] = f["vwap_running"]
    out["ratio_close_vwap"] = f["ratio_close_vwap"]
    out["posicion_en_sesion"] = f["posicion_en_sesion"]
    out["en_sesion"] = f["en_sesion"].astype(float)
    out["es_cierre_sesion"] = f["es_cierre_sesion"].astype(float)
    out["es_reapertura"] = f["es_reapertura"].astype(float)
    out["objetivo_barra_salida"] = float(hold_bars)
    out["umbral_margen"] = float(margen_vwap)
    return out


def generate_signals(df, margen_vwap, hold_bars):
    f = _session_fields(df)

    ratio_close_vwap = f["ratio_close_vwap"]
    es_cierre_sesion = f["es_cierre_sesion"]
    en_sesion = f["en_sesion"]
    posicion_en_sesion = f["posicion_en_sesion"]

    entries = es_cierre_sesion & ratio_close_vwap.notna() & (ratio_close_vwap > margen_vwap)
    entries = entries.fillna(False).astype(bool)

    exits = en_sesion & (posicion_en_sesion == float(hold_bars))
    exits = exits.fillna(False).astype(bool)

    return entries, exits