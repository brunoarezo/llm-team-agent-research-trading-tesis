import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Compresión de volatilidad y expansión en el DAX al abrir el efectivo
# ---------------------------------------------------------------------------
# Se asume que el índice de df está en hora CET/CEST (hora de mercado del
# efectivo alemán). La sesión de efectivo se define fija en 09:00-17:30.
# ---------------------------------------------------------------------------

HORA_APERTURA_MIN = 9 * 60        # 09:00 -> minutos desde medianoche
HORA_CIERRE_MIN = 17 * 60 + 30    # 17:30 -> minutos desde medianoche

PARAM_SPACE = {
    "n_barras_rango": (3, 10, "int"),        # nº de barras pre-apertura que definen el rango
    "percentil_compresion": (20.0, 60.0, "float"),  # umbral de percentil para "compresión"
    "lookback_dias": (20, 120, "int"),       # historial usado para el percentil del rango
    "n_barras_entrada": (2, 8, "int"),       # ventana (en barras) tras la apertura para entrar
}


def _rank_pct(w):
    # posición relativa (0-1) del último valor de la ventana dentro de la ventana,
    # ignorando NaN. Es causal: la ventana solo contiene el día actual y días previos.
    w = w[~np.isnan(w)]
    if len(w) == 0:
        return np.nan
    actual = w[-1]
    return float((w <= actual).sum()) / float(len(w))


def indicators(df, n_barras_rango, percentil_compresion, lookback_dias, n_barras_entrada):
    idx = df.index
    minutos_dia = idx.hour * 60 + idx.minute
    dia = idx.normalize()

    es_preapertura = pd.Series(minutos_dia < HORA_APERTURA_MIN, index=idx)
    es_sesion = pd.Series(
        (minutos_dia >= HORA_APERTURA_MIN) & (minutos_dia <= HORA_CIERRE_MIN), index=idx
    )

    ayuda = pd.DataFrame(
        {
            "high": df["high"],
            "low": df["low"],
            "dia": dia,
            "preapertura": es_preapertura,
            "sesion": es_sesion,
        },
        index=idx,
    )

    rango_max = pd.Series(np.nan, index=idx)
    rango_min = pd.Series(np.nan, index=idx)

    # Para cada día: el rango pre-apertura se calcula SOLO con las últimas
    # n_barras_rango barras anteriores a las 09:00 (ya conocidas al abrir),
    # y se asigna únicamente a las barras de sesión de ESE MISMO día.
    for _, g in ayuda.groupby("dia"):
        pre = g[g["preapertura"]]
        if len(pre) == 0:
            continue
        pre_tail = pre.tail(n_barras_rango)
        rmax = pre_tail["high"].max()
        rmin = pre_tail["low"].min()
        ses_idx = g.index[g["sesion"]]
        if len(ses_idx) > 0:
            rango_max.loc[ses_idx] = rmax
            rango_min.loc[ses_idx] = rmin

    rango_ancho = rango_max - rango_min
    rango_medio = (rango_max + rango_min) / 2.0

    # Un valor de ancho por día (constante durante la sesión de ese día)
    ancho_por_dia = rango_ancho.groupby(dia).mean()

    min_periods = max(5, lookback_dias // 4)
    percentil_por_dia = ancho_por_dia.rolling(
        window=lookback_dias, min_periods=min_periods
    ).apply(_rank_pct, raw=True)

    dia_series = pd.Series(dia, index=idx)
    percentil_rango = dia_series.map(percentil_por_dia)
    percentil_rango = percentil_rango.where(es_sesion)  # solo tiene sentido durante la sesión

    # nº de barra dentro de la sesión (0 = primera barra tras la apertura)
    n_barra_sesion = pd.Series(np.nan, index=idx)
    if es_sesion.any():
        n_barra_sesion.loc[es_sesion] = ayuda.loc[es_sesion].groupby("dia").cumcount()

    out = pd.DataFrame(
        {
            "es_preapertura": es_preapertura,
            "es_sesion": es_sesion,
            "rango_max": rango_max,
            "rango_min": rango_min,
            "rango_ancho": rango_ancho,
            "rango_medio": rango_medio,
            "percentil_rango": percentil_rango,
            "n_barra_sesion": n_barra_sesion,
        },
        index=idx,
    )
    return out


def generate_signals(df, n_barras_rango, percentil_compresion, lookback_dias, n_barras_entrada):
    ind = indicators(df, n_barras_rango, percentil_compresion, lookback_dias, n_barras_entrada)

    es_sesion = ind["es_sesion"].fillna(False).astype(bool)

    comprimido = ind["percentil_rango"] <= (percentil_compresion / 100.0)
    ventana_entrada = ind["n_barra_sesion"] < n_barras_entrada
    ruptura = df["close"] > ind["rango_max"]

    entries = (comprimido & ventana_entrada & ruptura & es_sesion).fillna(False)

    # Salida por punto medio del rango pre-apertura, solo durante la sesión
    bajo_medio = (df["close"] < ind["rango_medio"]) & es_sesion

    # Salida al final de la sesión de efectivo: última barra de sesión de cada día
    dia = df.index.normalize()
    marcas_ts = pd.Series(df.index, index=df.index)
    ts_en_sesion = marcas_ts.where(es_sesion)
    ultimo_ts_sesion_dia = ts_en_sesion.groupby(dia).transform("max")
    ultima_barra_sesion = es_sesion & (marcas_ts == ultimo_ts_sesion_dia)

    exits = (bajo_medio | ultima_barra_sesion).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits