import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (9, 13, "int"),
    "umbral_viernes": (-0.03, 0.03, "float"),
    "n_tendencia": (10, 100, "int"),
    "hold_bars": (1, 10, "int"),
}


def _retorno_viernes_por_lunes(df):
    """
    Para cada barra devuelve el retorno del viernes previo (cierre de la
    última barra del viernes frente al cierre de la última barra del
    jueves de esa misma semana), asignado solo a las barras del lunes
    siguiente. El resto de filas quedan en NaN. No usa información
    futura: viernes y jueves ya cerraron antes de que exista cualquier
    barra del lunes en cuestión.
    """
    fecha = df.index.normalize()
    cierre_diario = df["close"].groupby(fecha).last()

    weekday = df.index.dayofweek  # lunes=0 ... viernes=4
    es_lunes = weekday == 0
    fechas_lunes = pd.Index(sorted(pd.unique(fecha[es_lunes])))

    retorno_por_lunes = {}
    for f_lunes in fechas_lunes:
        f_viernes = f_lunes - pd.Timedelta(days=3)
        f_jueves = f_lunes - pd.Timedelta(days=4)
        if f_viernes in cierre_diario.index and f_jueves in cierre_diario.index:
            c_viernes = cierre_diario.loc[f_viernes]
            c_jueves = cierre_diario.loc[f_jueves]
            retorno_por_lunes[f_lunes] = (
                c_viernes / c_jueves - 1.0 if c_jueves != 0 else np.nan
            )
        else:
            retorno_por_lunes[f_lunes] = np.nan

    serie_lunes = pd.Series(retorno_por_lunes, dtype=float)
    mapeado = fecha.map(serie_lunes)
    resultado = pd.Series(mapeado, index=df.index, dtype=float)
    resultado[~es_lunes] = np.nan
    return resultado


def indicators(df, hora_entrada, umbral_viernes, n_tendencia, hold_bars):
    sma_tendencia = df["close"].rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    retorno_viernes = _retorno_viernes_por_lunes(df)

    weekday = df.index.dayofweek
    hora = df.index.hour
    fecha = df.index.normalize()

    es_lunes = pd.Series(weekday == 0, index=df.index)
    cond_hora = pd.Series(hora >= hora_entrada, index=df.index)
    contador_hora_valida = cond_hora.groupby(fecha).cumsum()
    primera_barra_valida = cond_hora & (contador_hora_valida == 1)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["retorno_viernes_previo"] = retorno_viernes
    out["es_lunes"] = es_lunes.astype(float)
    out["primera_barra_valida"] = primera_barra_valida.astype(float)
    out["close_vs_sma"] = df["close"] - sma_tendencia
    return out


def generate_signals(df, hora_entrada, umbral_viernes, n_tendencia, hold_bars):
    ind = indicators(df, hora_entrada, umbral_viernes, n_tendencia, hold_bars)

    es_lunes = ind["es_lunes"] == 1.0
    primera_barra_valida = ind["primera_barra_valida"] == 1.0
    viernes_debil = (ind["retorno_viernes_previo"] < umbral_viernes).fillna(False)
    tendencia_alcista = (df["close"] > ind["sma_tendencia"]).fillna(False)

    entries = es_lunes & primera_barra_valida & viernes_debil & tendencia_alcista
    entries = entries.fillna(False)

    exits = entries.shift(hold_bars, fill_value=False)

    return entries, exits