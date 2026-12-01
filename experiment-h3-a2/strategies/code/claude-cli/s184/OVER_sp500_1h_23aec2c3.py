import pandas as pd

PARAM_SPACE = {
    "hora_apertura": (6, 12, "int"),
    "hora_cierre": (13, 20, "int"),
    "umbral_retroceso": (-0.015, 0.015, "float"),
    "sma_periodo": (10, 150, "int"),
}


def indicators(df, hora_apertura, hora_cierre, umbral_retroceso, sma_periodo):
    hours = df.index.hour
    dates = df.index.normalize()

    es_barra_apertura = hours == hora_apertura
    es_barra_cierre = hours == hora_cierre

    # Apertura de la sesión de contado del día: se fija en la barra de
    # apertura declarada y se mantiene (ffill) SOLO dentro del mismo día
    # calendario, nunca se propaga desde el día anterior.
    apertura_sesion_raw = df["open"].where(es_barra_apertura)
    apertura_sesion = apertura_sesion_raw.groupby(dates).ffill()

    # Retorno de la sesión de contado transcurrida hasta la barra actual.
    # Solo tiene sentido (y solo se usa) en la barra de cierre declarada.
    retorno_sesion = df["close"] / apertura_sesion - 1.0

    # Serie de cierres diarios de contado: el valor solo existe en la barra
    # de cierre declarada de cada día; se calcula la media móvil sobre esa
    # serie (sin huecos futuros) y se mantiene constante (ffill) hasta el
    # siguiente cierre.
    cierre_diario = df["close"].where(es_barra_cierre)
    cierre_diario_compacto = cierre_diario.dropna()
    sma_compacta = cierre_diario_compacto.rolling(
        window=sma_periodo, min_periods=sma_periodo
    ).mean()
    sma_cierres_diarios = sma_compacta.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["hora"] = hours.astype(float)
    out["retorno_sesion"] = retorno_sesion
    out["sma_cierres_diarios"] = sma_cierres_diarios
    out["es_barra_cierre"] = es_barra_cierre.astype(float)
    out["es_barra_apertura"] = es_barra_apertura.astype(float)
    return out


def generate_signals(df, hora_apertura, hora_cierre, umbral_retroceso, sma_periodo):
    ind = indicators(df, hora_apertura, hora_cierre, umbral_retroceso, sma_periodo)

    es_barra_cierre = ind["es_barra_cierre"] > 0.5
    es_barra_apertura = ind["es_barra_apertura"] > 0.5

    # Filtro de retroceso: la sesión de contado del día fue negativa o
    # solo ligeramente positiva (por debajo del umbral pequeño).
    condicion_retroceso = ind["retorno_sesion"] < umbral_retroceso

    # Filtro de tendencia: evitar tenencias nocturnas en desplome
    # estructural exigiendo cierre por encima de la media larga de
    # cierres diarios.
    condicion_tendencia = df["close"] > ind["sma_cierres_diarios"]

    entries = es_barra_cierre & condicion_retroceso.fillna(False) & condicion_tendencia.fillna(False)
    exits = es_barra_apertura

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits