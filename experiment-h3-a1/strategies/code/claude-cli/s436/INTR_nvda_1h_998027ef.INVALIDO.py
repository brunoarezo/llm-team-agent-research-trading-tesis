import pandas as pd
import numpy as np

PARAM_SPACE = {
    "day_ret_min": (0.0, 0.01, "float"),
    "vol_ratio_min": (1.0, 2.0, "float"),
    "vol_median_window": (10, 60, "int"),
    "trend_ma": (0, 50, "int"),
}


def _session_markers(df):
    """
    Identifica, de forma causal, la barra PENULTIMA y la barra ULTIMA de la
    sesion regular de EE.UU. usando exclusivamente la hora del reloj de cada
    barra (metadato de calendario conocido de antemano, no dato de mercado
    futuro). Se asume que las barras horarias quedan marcadas con la hora de
    INICIO del periodo y que la sesion regular cierra a las 16:00, de modo
    que la barra que comienza a las 15:00 es la ultima barra (cubre
    15:00-16:00) y la que comienza a las 14:00 es la penultima.
    Esto no usa ninguna barra futura: la hora de cada vela es conocida en el
    instante en que esa vela se forma.
    """
    hours = df.index.hour
    is_last_bar = hours == 15
    is_penultimate_bar = hours == 14
    return is_penultimate_bar, is_last_bar


def indicators(df, day_ret_min, vol_ratio_min, vol_median_window, trend_ma):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    dates = df.index.date
    day_key = pd.Series(dates, index=df.index)

    # Primer open de la sesion del dia (conocido desde la primera barra del
    # dia en adelante, nunca usa barras futuras dentro del dia: el primer
    # open ya ocurrio antes de cualquier barra posterior del mismo dia).
    first_open_of_day = open_.groupby(day_key).transform("first")

    # Retorno acumulado del dia hasta la barra actual.
    day_ret = close / first_open_of_day - 1.0

    # Mediana de volumen de tics para la misma hora del dia, usando solo
    # barras pasadas (ventana rolling hacia atras, sin shift negativo).
    hour_key = df.index.hour
    vol_by_hour = volume.groupby(hour_key)
    vol_median_same_hour = vol_by_hour.transform(
        lambda s: s.rolling(window=vol_median_window, min_periods=vol_median_window).median()
    )
    vol_ratio = volume / vol_median_same_hour.replace(0.0, np.nan)

    # Media movil de tendencia (0 desactiva el filtro).
    if trend_ma and trend_ma > 0:
        trend_ma_value = close.rolling(window=trend_ma, min_periods=trend_ma).mean()
    else:
        trend_ma_value = pd.Series(np.nan, index=df.index)

    is_penultimate_bar, is_last_bar = _session_markers(df)

    out = pd.DataFrame(
        {
            "day_ret": day_ret,
            "vol_ratio": vol_ratio,
            "trend_ma_value": trend_ma_value,
            "is_penultimate_bar": is_penultimate_bar.astype(float),
            "is_last_bar": is_last_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, day_ret_min, vol_ratio_min, vol_median_window, trend_ma):
    ind = indicators(df, day_ret_min, vol_ratio_min, vol_median_window, trend_ma)

    close = df["close"]

    is_penultimate_bar = ind["is_penultimate_bar"] > 0.5
    is_last_bar = ind["is_last_bar"] > 0.5

    cond_day_ret = ind["day_ret"] >= day_ret_min
    cond_vol = ind["vol_ratio"] >= vol_ratio_min

    if trend_ma and trend_ma > 0:
        cond_trend = close > ind["trend_ma_value"]
    else:
        cond_trend = pd.Series(True, index=df.index)

    entries = is_penultimate_bar & cond_day_ret & cond_vol & cond_trend
    exits = is_last_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits