import pandas as pd
import numpy as np

PARAM_SPACE = {
    "r": (0.3, 1.0, "float"),
    "D": (10, 60, "int"),
    "L": (5, 40, "int"),
    "hora_cierre": (10, 23, "int"),
}


def indicators(df, r, D, L, hora_cierre):
    # Fecha de cotización de cada barra (sin componente horaria).
    date = df.index.normalize()

    # Rango intradía "hasta ahora" dentro del día en curso: cummax/cummin
    # solo usan barras pasadas y la actual del MISMO día -> causal, nunca
    # mira barras futuras (ni siquiera futuras del mismo día).
    day_high_so_far = df["high"].groupby(date).cummax()
    day_low_so_far = df["low"].groupby(date).cummin()
    range_so_far = (day_high_so_far - day_low_so_far) / df["close"]

    # La "última barra disponible del día" se identifica por un criterio
    # fijo de reloj (la hora de la propia barra, conocida en el instante en
    # que esa barra cierra), NO comparando con la fecha de la barra
    # siguiente (eso sería shift(-1) y usaría información futura).
    is_close_bar = df.index.hour == hora_cierre

    # Serie diaria (una fila por fecha) con el rango relativo ya realizado
    # en la barra de cierre de cada día. Solo existe un valor por día en el
    # instante en que esa barra de cierre ocurre.
    close_dates = date[is_close_bar]
    daily_range_series = pd.Series(
        range_so_far[is_close_bar].values, index=pd.Index(close_dates)
    )
    daily_range_series = daily_range_series.groupby(level=0).last().sort_index()

    daily_close_series = pd.Series(
        df["close"][is_close_bar].values, index=pd.Index(close_dates)
    )
    daily_close_series = daily_close_series.groupby(level=0).last().sort_index()

    # Mediana del rango relativo de los D días ANTERIORES: shift(1) sobre la
    # serie DIARIA mueve el valor de un día atrás hacia adelante, lo cual es
    # estrictamente histórico (no es el shift(-1) prohibido, que miraría
    # hacia el futuro).
    median_daily = daily_range_series.rolling(D).median().shift(1)
    ma_daily = daily_close_series.rolling(L).mean().shift(1)

    # Se propaga el valor diario (calculado solo con días pasados) a todas
    # las barras intradía del día correspondiente. Como median_daily/ma_daily
    # de la fecha d nunca usan datos de la propia fecha d, esto no introduce
    # información futura dentro del día.
    median_mapped = pd.Series(date.map(median_daily).to_numpy(), index=df.index)
    ma_mapped = pd.Series(date.map(ma_daily).to_numpy(), index=df.index)

    range_ratio = range_so_far / median_mapped

    out = pd.DataFrame(index=df.index)
    out["range_so_far"] = range_so_far
    out["is_close_bar"] = is_close_bar.astype(float)
    out["median_range_scaled"] = median_mapped
    out["range_ratio"] = range_ratio
    out["ma_close_daily"] = ma_mapped
    return out


def generate_signals(df, r, D, L, hora_cierre):
    ind = indicators(df, r, D, L, hora_cierre)
    date = df.index.normalize()

    is_close_bar = ind["is_close_bar"] > 0.5
    cond_range = ind["range_ratio"] < r
    cond_trend = df["close"] > ind["ma_close_daily"]

    entries = is_close_bar & cond_range & cond_trend
    entries = entries.fillna(False)

    # Primera barra de una nueva fecha de cotización: se detecta comparando
    # con la fecha de la barra ANTERIOR (shift(1), pasado), nunca con la
    # siguiente. Es la señal de salida (overnight de una sola noche).
    date_series = pd.Series(date, index=df.index)
    prev_date = date_series.shift(1)
    is_first_bar_of_date = date_series != prev_date
    is_first_bar_of_date.iloc[0] = False

    exits = is_first_bar_of_date.fillna(False)

    return entries.astype(bool), exits.astype(bool)