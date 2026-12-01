import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_dias": (10, 60, "int"),
    "rango_pct": (0.2, 0.7, "float"),
    "barras_sesion": (5, 9, "int"),
    "debilidad_umbral": (-0.5, 0.5, "float"),
    "penultima_offset": (1, 3, "int"),
}


def _session_id(df):
    return df.index.normalize()


def indicators(df, lookback_dias, rango_pct, barras_sesion, debilidad_umbral, penultima_offset):
    sess = _session_id(df)
    idx_en_sesion = df.groupby(sess).cumcount()

    high_acum = df.groupby(sess)["high"].cummax()
    low_acum = df.groupby(sess)["low"].cummin()
    rango_intradia = (high_acum - low_acum) / df["close"]

    suma_close_acum = df.groupby(sess)["close"].cumsum()
    n_acum = idx_en_sesion + 1
    media_close_acum = suma_close_acum / n_acum
    debilidad = (df["close"] - media_close_acum) / media_close_acum

    dias_unicos = pd.Series(sess.unique())
    rango_fin_dia = rango_intradia.groupby(sess).last()
    rango_fin_dia = rango_fin_dia.reindex(dias_unicos.values)

    umbral_rango_por_dia = rango_fin_dia.rolling(
        window=lookback_dias, min_periods=max(3, lookback_dias // 3)
    ).apply(lambda x: np.nanpercentile(x, rango_pct * 100), raw=True)
    umbral_rango_por_dia = umbral_rango_por_dia.shift(1)

    umbral_rango = sess.map(umbral_rango_por_dia)

    n_barras_dia = df.groupby(sess)["close"].transform("size")
    es_penultima = (idx_en_sesion == (n_barras_dia - penultima_offset)) & (
        n_barras_dia >= barras_sesion
    )
    es_primera_barra_dia = idx_en_sesion == 0

    out = pd.DataFrame(index=df.index)
    out["rango_intradia"] = rango_intradia
    out["debilidad"] = debilidad
    out["umbral_rango"] = umbral_rango
    out["es_penultima_barra"] = es_penultima
    out["es_primera_barra_dia"] = es_primera_barra_dia
    out["n_barras_dia"] = n_barras_dia
    return out


def generate_signals(df, lookback_dias, rango_pct, barras_sesion, debilidad_umbral, penultima_offset):
    ind = indicators(
        df, lookback_dias, rango_pct, barras_sesion, debilidad_umbral, penultima_offset
    )

    condicion_rango = ind["rango_intradia"] < ind["umbral_rango"]
    condicion_debilidad = ind["debilidad"] < debilidad_umbral

    entries = (
        ind["es_penultima_barra"]
        & condicion_rango
        & condicion_debilidad
        & ind["umbral_rango"].notna()
    ).fillna(False)

    exits = ind["es_primera_barra_dia"].fillna(False)
    exits = exits & (~entries.groupby(_session_id(df)).cumsum().eq(0)).shift(1).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits