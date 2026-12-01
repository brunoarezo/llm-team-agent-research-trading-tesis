import pandas as pd

PARAM_SPACE = {
    "periodo": (5, 40, "int"),
    "k": (0.1, 2.0, "float"),
}

ENTRY_HOUR = 8  # barra que cierra a las 08:00 UTC = primera hora de contado (07:00-08:00)
EXIT_HOUR = 15  # barra que cierra a las 15:00 UTC = fin de la sesion de contado


def indicators(df, periodo, k):
    idx = df.index
    date = pd.Series(idx.normalize(), index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_open_bar = hour == ENTRY_HOUR

    # Retorno de cada barra usando solo su propio open/close: se conoce en
    # el cierre de esa misma barra, nunca es informacion futura.
    ret = df["close"] / df["open"] - 1.0

    # Retorno de la barra de apertura; NaN en el resto de horas del dia (no
    # se rellena ni hacia atras ni hacia adelante).
    ret_open = ret.where(is_open_bar)

    # Serie con un valor por dia (el retorno de la barra de apertura de ESE
    # dia), indexada por fecha para poder construir la media movil diaria.
    ret_open_daily = ret_open.dropna()
    ret_open_daily.index = date[is_open_bar].values
    ret_open_daily = ret_open_daily[~ret_open_daily.index.duplicated(keep="first")]

    # Media de |ret_open| de los `periodo` dias PREVIOS. rolling() sobre la
    # serie diaria incluye el dia en curso en su ventana; el shift(1)
    # desplaza el resultado un dia hacia adelante para que, en el dia D, el
    # valor mostrado use solo dias estrictamente anteriores a D (ya cerrados).
    umbral_medio_abs_daily = (
        ret_open_daily.abs().rolling(periodo, min_periods=periodo).mean().shift(1)
    )

    # Se proyecta ese valor diario (que depende solo de dias anteriores ya
    # cerrados) sobre todas las barras del dia correspondiente. No hay fuga:
    # el valor no usa ninguna barra del dia actual, solo dias pasados.
    umbral_medio_abs = date.map(umbral_medio_abs_daily)
    umbral_ret = k * umbral_medio_abs

    # Minimo de la barra de apertura. Solo se conoce a partir de que esa
    # barra cierra (hour==ENTRY_HOUR); el ffill agrupado por dia arrastra ese
    # valor unicamente hacia horas POSTERIORES del mismo dia (nunca hacia
    # atras), y se anula explicitamente para las horas previas a la apertura.
    low_open_raw = df["low"].where(is_open_bar)
    low_open = low_open_raw.groupby(date).ffill()
    low_open = low_open.where(hour >= ENTRY_HOUR)

    out = pd.DataFrame(
        {
            "ret": ret,
            "ret_open": ret_open,
            "umbral_medio_abs": umbral_medio_abs,
            "umbral_ret": umbral_ret,
            "low_open": low_open,
        },
        index=idx,
    )
    return out


def generate_signals(df, periodo, k):
    ind = indicators(df, periodo, k)
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)

    is_open_bar = hour == ENTRY_HOUR
    is_close_bar = hour == EXIT_HOUR
    is_after_open_same_day = (hour > ENTRY_HOUR) & (hour <= EXIT_HOUR)

    ret_open = ind["ret_open"]
    umbral_ret = ind["umbral_ret"]
    low_open = ind["low_open"]

    # Entrada: cierre de la barra de apertura (08:00 UTC), tramo alcista y
    # significativo frente a la media de aperturas de los dias previos.
    entry_condition = (
        is_open_bar
        & ret_open.notna()
        & (ret_open > 0.0)
        & umbral_ret.notna()
        & (ret_open > umbral_ret)
    )

    entries = pd.Series(False, index=idx)
    entries.loc[entry_condition] = True

    # Salida por stop: el precio perfora el minimo de la barra de apertura
    # en cualquier barra posterior del mismo dia (invalida la tesis de
    # descarga compradora).
    stop_hit = is_after_open_same_day & low_open.notna() & (df["low"] < low_open)

    # Salida programada: cierre de la sesion de contado (15:00 UTC).
    session_close = is_close_bar

    exits = pd.Series(False, index=idx)
    exits.loc[stop_hit | session_close] = True

    return entries, exits