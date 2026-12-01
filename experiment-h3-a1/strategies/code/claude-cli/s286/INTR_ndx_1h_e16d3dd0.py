import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (12, 21, "int"),
    "hold_bars": (1, 12, "int"),
    "dow_entrada": (4, 5, "int"),
    "min_gap_bars": (12, 72, "int"),
}


def indicators(df, hora_entrada, hold_bars, dow_entrada, min_gap_bars):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # Marca continua: distancia (en barras) desde la última barra de cierre
    # semanal candidata (día = dow_entrada, hora = hora_entrada).
    es_barra_cierre = (dow == dow_entrada) & (hour == hora_entrada)

    # Contador continuo de barras transcurridas desde la última reapertura
    # detectada (cambio de día de semana hacia atrás, i.e. salto de calendario
    # de domingo/viernes a lunes). Se usa gap entre timestamps consecutivos.
    ts = pd.Series(idx, index=idx)
    delta_horas = ts.diff().dt.total_seconds() / 3600.0
    delta_horas = delta_horas.fillna(0.0)

    # Un hueco de fin de semana se detecta cuando el salto entre barras
    # consecutivas supera min_gap_bars horas (proxy del cierre de mercado
    # de viernes tarde a la reapertura de domingo/lunes).
    es_reapertura = delta_horas > float(min_gap_bars)

    # Contador de barras desde la última reapertura detectada (0 en la propia
    # barra de reapertura, crece 1 por barra después).
    grupo = es_reapertura.cumsum()
    barras_desde_reapertura = df.groupby(grupo).cumcount()

    out = pd.DataFrame(index=idx)
    out["dow"] = dow.astype(float)
    out["hour"] = hour.astype(float)
    out["es_barra_cierre_viernes"] = es_barra_cierre.astype(float)
    out["delta_horas"] = delta_horas
    out["es_reapertura"] = es_reapertura.astype(float)
    out["barras_desde_reapertura"] = barras_desde_reapertura.astype(float)
    return out


def generate_signals(df, hora_entrada, hold_bars, dow_entrada, min_gap_bars):
    ind = indicators(df, hora_entrada, hold_bars, dow_entrada, min_gap_bars)

    entries = ind["es_barra_cierre_viernes"] > 0.5

    # Salida en la barra número hold_bars tras la reapertura semanal
    # (barras_desde_reapertura cuenta 0,1,2,... desde la primera barra
    # posterior al hueco; hold_bars-1 es entonces la barra de salida deseada).
    salida_objetivo = float(hold_bars - 1)
    exits = ind["barras_desde_reapertura"] == salida_objetivo

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits