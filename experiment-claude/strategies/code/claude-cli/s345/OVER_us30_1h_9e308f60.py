import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_rango": (0.2, 1.5, "float"),
    "ma_filtro": (10, 100, "int"),
    "n_sesiones": (5, 60, "int"),
}


def _session_date(df):
    # Fecha de calendario de cada barra (sin componente horario).
    return pd.Series(pd.to_datetime(df.index).date, index=df.index)


def indicators(df, umbral_rango, ma_filtro, n_sesiones):
    sesion = _session_date(df)

    # Rango de la sesión EN CURSO, acumulado solo con barras ya cerradas
    # (cummax/cummin dentro del grupo de la sesión actual). No usa nada
    # posterior a la barra actual.
    cum_high = df.groupby(sesion)["high"].cummax()
    cum_low = df.groupby(sesion)["low"].cummin()
    rango_sesion_actual = cum_high - cum_low

    # Rango TOTAL de cada sesión ya completada en el pasado. Se calcula una
    # sola vez por fecha (cada fecha usa exclusivamente sus propias barras),
    # y luego se desplaza un día para que, al mapearlo sobre las barras de
    # la sesión X, solo contenga información de sesiones estrictamente
    # anteriores a X (que ya cerraron por completo).
    rango_por_sesion = df.groupby(sesion).apply(
        lambda g: g["high"].max() - g["low"].min()
    )
    rango_por_sesion.index = pd.to_datetime(rango_por_sesion.index)
    rango_por_sesion = rango_por_sesion.sort_index()

    avg_rango_prev_por_fecha = (
        rango_por_sesion.shift(1).rolling(n_sesiones).mean()
    )

    sesion_dt = pd.to_datetime(sesion)
    avg_rango_prev = sesion_dt.map(avg_rango_prev_por_fecha)
    avg_rango_prev = pd.Series(avg_rango_prev.values, index=df.index)

    ratio_rango = rango_sesion_actual / avg_rango_prev

    ma_cierre = df["close"].rolling(ma_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_sesion_actual"] = rango_sesion_actual
    out["avg_rango_prev"] = avg_rango_prev
    out["ratio_rango"] = ratio_rango
    out["ma_cierre"] = ma_cierre
    return out


def generate_signals(df, umbral_rango, ma_filtro, n_sesiones):
    ind = indicators(df, umbral_rango, ma_filtro, n_sesiones)

    horas = pd.to_datetime(df.index).hour

    # La sesión regular de EE. UU. (09:30-16:00 hora de mercado) cubierta por
    # barras de 1h cerradas hace que la última barra regular sea la que
    # cierra a las 16:00 (barra etiquetada a las 15:00) y la primera barra
    # de la sesión siguiente sea la que cierra a las 11:00 (barra etiquetada
    # a las 10:00). Ambos valores dependen solo de la marca de tiempo propia
    # de cada barra (hora de calendario fija del mercado), nunca de datos
    # futuros de precio.
    es_ultima_barra_sesion = pd.Series(horas == 15, index=df.index)
    es_primera_barra_sesion = pd.Series(horas == 10, index=df.index)

    filtro_rango = ind["ratio_rango"] < umbral_rango
    filtro_tendencia = df["close"] > ind["ma_cierre"]

    entries = es_ultima_barra_sesion & filtro_rango & filtro_tendencia
    entries = entries.fillna(False)

    exits = es_primera_barra_sesion.fillna(False)

    return entries, exits