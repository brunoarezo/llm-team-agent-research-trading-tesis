import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dias_rango": (10, 40, "int"),
    "factor_rango": (0.6, 1.4, "float"),
    "dias_sma": (20, 100, "int"),
    "barras_sesion": (2, 6, "int"),
}


def _daily_aggregates(df, dias_rango, factor_rango, dias_sma, barras_sesion):
    """Construye, sobre barras de 2h, los agregados diarios ya cerrados
    (rango diario, mediana móvil del rango, SMA del cierre) y los propaga
    hacia adelante alineados con el índice intradía, usando solo información
    de jornadas anteriores completas (nunca la jornada en curso)."""
    dia = df.index.normalize()

    high_diario = df["high"].groupby(dia).transform("max")
    low_diario = df["low"].groupby(dia).transform("min")
    rango_diario_actual = high_diario - low_diario

    # último cierre de cada jornada, por barra
    ultimo_close_dia = df["close"].groupby(dia).transform("last")

    # Series únicas por jornada (una fila por día) para calcular estadísticos
    # históricos con datos exclusivamente de jornadas ya cerradas.
    dias_unicos = pd.Index(dia.unique())
    rango_por_dia = rango_diario_actual.groupby(dia).first().reindex(dias_unicos)
    close_por_dia = ultimo_close_dia.groupby(dia).first().reindex(dias_unicos)

    mediana_rango_prev = rango_por_dia.rolling(dias_rango, min_periods=dias_rango).median().shift(1)
    sma_close_prev = close_por_dia.rolling(dias_sma, min_periods=dias_sma).mean().shift(1)
    rango_prev = rango_por_dia.shift(1)
    close_prev = close_por_dia.shift(1)

    umbral_rango_prev = mediana_rango_prev * factor_rango

    # Mapear estos valores "de la jornada anterior" a cada barra del día actual
    mapa_rango_prev = rango_prev.reindex(dia).to_numpy()
    mapa_umbral_prev = umbral_rango_prev.reindex(dia).to_numpy()
    mapa_close_prev = close_prev.reindex(dia).to_numpy()
    mapa_sma_prev = sma_close_prev.reindex(dia).to_numpy()

    idx = df.index
    rango_prev_s = pd.Series(mapa_rango_prev, index=idx)
    umbral_prev_s = pd.Series(mapa_umbral_prev, index=idx)
    close_prev_s = pd.Series(mapa_close_prev, index=idx)
    sma_prev_s = pd.Series(mapa_sma_prev, index=idx)

    # Posición de la barra dentro de cada jornada (0 = primera barra de la sesión)
    pos_en_dia = df.groupby(dia).cumcount()
    n_barras_dia = df["close"].groupby(dia).transform("size")

    es_ultima_barra_sesion = (pos_en_dia == (barras_sesion - 1)) & (n_barras_dia >= barras_sesion)
    es_primera_barra_sesion = pos_en_dia == 0

    out = pd.DataFrame(index=idx)
    out["rango_diario_previo"] = rango_prev_s
    out["umbral_rango_previo"] = umbral_prev_s
    out["close_diario_previo"] = close_prev_s
    out["sma_close_previo"] = sma_prev_s
    out["condicion_rango"] = (rango_prev_s < umbral_prev_s).astype(float)
    out["condicion_tendencia"] = (close_prev_s > sma_prev_s).astype(float)
    out["es_ultima_barra_sesion"] = es_ultima_barra_sesion.astype(float)
    out["es_primera_barra_sesion"] = es_primera_barra_sesion.astype(float)

    return out


def indicators(df, dias_rango, factor_rango, dias_sma, barras_sesion):
    return _daily_aggregates(df, dias_rango, factor_rango, dias_sma, barras_sesion)


def generate_signals(df, dias_rango, factor_rango, dias_sma, barras_sesion):
    ind = _daily_aggregates(df, dias_rango, factor_rango, dias_sma, barras_sesion)

    filtro_valido = ind["rango_diario_previo"].notna() & ind["sma_close_previo"].notna()

    entradas = (
        (ind["es_ultima_barra_sesion"] == 1.0)
        & (ind["condicion_rango"] == 1.0)
        & (ind["condicion_tendencia"] == 1.0)
        & filtro_valido
    ).fillna(False)

    salidas = (ind["es_primera_barra_sesion"] == 1.0).fillna(False)

    entradas = entradas.astype(bool)
    salidas = salidas.astype(bool)

    return entradas, salidas