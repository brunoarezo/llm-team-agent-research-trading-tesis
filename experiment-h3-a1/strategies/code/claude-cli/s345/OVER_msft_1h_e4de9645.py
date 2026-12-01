import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (0.5, 4.0, "float"),
    "pos_cierre_min": (0.4, 0.9, "float"),
    "barras_sesion": (5, 10, "int"),
}


def _session_position(df, barras_sesion):
    n = len(df)
    idx = np.arange(n)
    pos_en_sesion = idx % barras_sesion
    es_ultima = pos_en_sesion == (barras_sesion - 1)
    es_primera = pos_en_sesion == 0
    sesion_id = idx // barras_sesion
    return pd.Series(pos_en_sesion, index=df.index), pd.Series(es_ultima, index=df.index), \
        pd.Series(es_primera, index=df.index), pd.Series(sesion_id, index=df.index)


def indicators(df, umbral_caida, pos_cierre_min, barras_sesion):
    barras_sesion = int(barras_sesion)
    close = df["close"]
    high = df["high"]
    low = df["low"]

    _, es_ultima, es_primera, sesion_id = _session_position(df, barras_sesion)

    rango = (high - low).replace(0, np.nan)
    pos_cierre = (close - low) / rango
    pos_cierre = pos_cierre.fillna(0.0)

    # Primer cierre de la sesion actual: se propaga hacia adelante dentro de la sesion
    primer_close_sesion = close.where(es_primera).groupby(sesion_id).ffill()

    retorno_sesion = (close / primer_close_sesion - 1.0) * 100.0

    out = pd.DataFrame(index=df.index)
    out["pos_cierre"] = pos_cierre
    out["retorno_sesion_pct"] = retorno_sesion
    out["es_ultima_barra_sesion"] = es_ultima.astype(float)
    out["es_primera_barra_sesion"] = es_primera.astype(float)
    return out


def generate_signals(df, umbral_caida, pos_cierre_min, barras_sesion):
    barras_sesion = int(barras_sesion)
    ind = indicators(df, umbral_caida, pos_cierre_min, barras_sesion)

    es_ultima = ind["es_ultima_barra_sesion"].astype(bool)
    es_primera = ind["es_primera_barra_sesion"].astype(bool)

    cierre_fuerte = ind["pos_cierre"] > pos_cierre_min
    no_cayo_mucho = ind["retorno_sesion_pct"] > -umbral_caida

    entries = es_ultima & cierre_fuerte & no_cayo_mucho
    exits = es_primera

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits