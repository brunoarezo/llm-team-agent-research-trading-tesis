import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Patrón intradía de calendario en NDX 2h:
# compra del tramo de cierre americano en días de debilidad matinal ya
# materializada, sólo cuando la sesión previa se cerró por encima de su
# tendencia de medio plazo.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    # Umbral de caída acumulada (en %) que debe mostrar la sesión hasta el
    # cierre del tramo ANTERIOR al último para considerar que hubo
    # "debilidad matinal" real.
    "umbral_ret": (0.1, 2.0, "float"),
    # Nº de sesiones (barras diarias de cierre) para la media móvil de
    # tendencia estructural.
    "tendencia_n": (10, 60, "int"),
    # Nº mínimo de tramos de 2h que debe tener la sesión para que el
    # retorno acumulado matutino sea representativo (filtra medias
    # sesiones / festivos parciales).
    "min_barras_dia": (2, 5, "int"),
}


def _session_maps(df):
    """Columnas auxiliares por sesión (día calendario), sin usar datos futuros."""
    dates = pd.Series(df.index.date, index=df.index)
    grp = dates.groupby(dates)
    bar_num = grp.cumcount()                          # posición del tramo dentro del día (0-based)
    n_bars = dates.map(dates.value_counts())           # nº total de tramos de esa sesión
    open_dia = df.groupby(dates)["open"].transform("first")  # apertura de la sesión (dato ya conocido)
    return dates, bar_num, n_bars, open_dia


def indicators(df, umbral_ret, tendencia_n, min_barras_dia):
    dates, bar_num, n_bars, open_dia = _session_maps(df)

    is_ultimo_tramo = (bar_num == (n_bars - 1))

    # Retorno acumulado de la sesión hasta el cierre del tramo anterior
    # (barra ya cerrada, dato materializado -> no hay look-ahead).
    close_prev_bar = df["close"].shift(1)
    ret_acum_manana_pct = (close_prev_bar - open_dia) / open_dia * 100.0

    # Cierre de cada sesión (último tramo del día) y su media de tendencia,
    # calculados únicamente con sesiones ya completadas.
    daily_close = df.groupby(dates)["close"].last()
    daily_ma = daily_close.rolling(window=int(tendencia_n), min_periods=int(tendencia_n)).mean()
    daily_uptrend = daily_close > daily_ma

    # Estado de tendencia de la sesión PREVIA (desplazado 1 día calendario):
    # para evaluar la sesión D usamos únicamente lo ya cerrado en D-1.
    daily_uptrend_prev = daily_uptrend.shift(1)

    uptrend_prev_session = (
        dates.map(daily_uptrend_prev).astype("boolean").fillna(False)
    )

    out = pd.DataFrame(index=df.index)
    out["bar_num"] = bar_num.astype(float)
    out["n_bars_sesion"] = n_bars.astype(float)
    out["es_ultimo_tramo"] = is_ultimo_tramo.astype(float)
    out["ret_acum_manana_pct"] = ret_acum_manana_pct
    out["tendencia_previa_alcista"] = uptrend_prev_session.astype(float)
    out["umbral_ret_pct"] = float(umbral_ret)
    return out


def generate_signals(df, umbral_ret, tendencia_n, min_barras_dia):
    ind = indicators(df, umbral_ret, tendencia_n, min_barras_dia)
    dates, bar_num, n_bars, open_dia = _session_maps(df)

    suficientes_barras = n_bars >= int(min_barras_dia)
    es_ultimo_tramo = ind["es_ultimo_tramo"] > 0.5
    debilidad_matinal = ind["ret_acum_manana_pct"] < -float(umbral_ret)
    tendencia_ok = ind["tendencia_previa_alcista"] > 0.5

    entries = (
        es_ultimo_tramo
        & suficientes_barras
        & debilidad_matinal
        & tendencia_ok
    ).fillna(False).astype(bool)

    # Hold de un solo tramo: se compra en la apertura del último tramo y
    # se vende en el cierre de esa misma barra (cierre de contado del día).
    exits = entries.copy()

    return entries, exits