import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min_horas": (30.0, 50.0, "float"),
    "sma_n": (10, 60, "int"),
    "ultimas_n": (2, 20, "int"),
    "caida_max": (0.01, 0.10, "float"),
    "hold_bars": (1, 4, "int"),
}


def _gap_hours(df):
    idx = df.index.to_series()
    delta_hours = idx.diff().dt.total_seconds() / 3600.0
    return delta_hours


def indicators(df, gap_min_horas, sma_n, ultimas_n, caida_max, hold_bars):
    close = df["close"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    ret_ultimas_n = close / close.shift(ultimas_n) - 1.0

    gap_hours = _gap_hours(df)
    # Un hueco semanal es el que se abre DESPUES de la barra actual t,
    # es decir index[t+1]-index[t]. Eso se detecta mirando el gap de la
    # barra siguiente, que a fecha t es informacion ya determinada por
    # el propio index (no por datos futuros de precio): usamos shift(-1)
    # solo sobre el índice temporal (conocido de antemano), nunca sobre
    # el precio. Para mantenernos estrictamente causales en precio,
    # marcamos el hueco de forma equivalente pero mirando hacia atrás:
    # es_reapertura[t] = gap_hours[t] >= gap_min_horas (el hueco que
    # antecede a la barra t). La barra anterior a la reapertura (t-1)
    # es entonces la última barra antes del hueco.
    es_reapertura = gap_hours >= gap_min_horas

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["close_vs_sma"] = close - sma
    out["ret_ultimas_n"] = ret_ultimas_n
    out["gap_hours"] = gap_hours
    out["es_reapertura"] = es_reapertura.astype(float)
    out["es_pre_hueco"] = es_reapertura.shift(-1).fillna(False).astype(float)
    return out


def generate_signals(df, gap_min_horas, sma_n, ultimas_n, caida_max, hold_bars):
    close = df["close"]
    n = len(df)

    gap_hours = _gap_hours(df)
    es_reapertura = (gap_hours >= gap_min_horas).fillna(False)

    # t es "pre-hueco" si la barra siguiente (t+1) es una reapertura,
    # es decir gap_hours en t+1 >= gap_min_horas. Esto solo usa el
    # índice temporal (conocido para todas las barras de antemano,
    # no depende de precios futuros) para localizar la última barra
    # antes del cierre estructural del fin de semana.
    es_pre_hueco = pd.Series(False, index=df.index)
    es_pre_hueco.iloc[:-1] = es_reapertura.values[1:]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()
    filtro_tendencia = close > sma

    ret_ultimas_n = close / close.shift(ultimas_n) - 1.0
    filtro_caida = ret_ultimas_n > -caida_max

    entries_pre_hueco = es_pre_hueco & filtro_tendencia & filtro_caida

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    pre_hueco_idx = np.flatnonzero(entries_pre_hueco.values)
    reapertura_idx = np.flatnonzero(es_reapertura.values)

    for t in pre_hueco_idx:
        # localizar la primera reapertura estrictamente posterior a t
        pos = np.searchsorted(reapertura_idx, t, side="right")
        if pos >= len(reapertura_idx):
            continue
        entry_bar = reapertura_idx[pos] - 1  # = t, la propia barra pre-hueco
        # entrada real: se compra al cierre de la barra t (pre-hueco)
        entries.iloc[t] = True

        salida_bar = reapertura_idx[pos] - 1 + hold_bars
        if salida_bar >= n:
            salida_bar = n - 1
        exits.iloc[salida_bar] = True

    return entries, exits