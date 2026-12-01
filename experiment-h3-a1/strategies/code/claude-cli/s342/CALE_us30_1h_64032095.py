import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dias_antes": (1, 10, "int"),       # dias habiles al final del mes que forman la ventana
    "dias_despues": (1, 10, "int"),     # dias habiles al inicio del mes siguiente que forman la ventana
    "filtro_atr": (0.3, 3.0, "float"),  # maximo movimiento (en ATR) del dia habil anterior para no "perseguir"
    "stop_atr": (0.5, 5.0, "float"),    # stop en multiplos de ATR
    "horas_hold": (1, 24, "int"),       # barras (horas) maximas en posicion
}


def _ventana_mes(idx, dias_antes, dias_despues):
    """Calcula, a partir UNICAMENTE de la fecha propia de cada barra (calendario,
    nada de precios ni de barras futuras), si esa barra cae en la ventana de
    giro de mes: ultimos `dias_antes` dias habiles del mes en curso o primeros
    `dias_despues` dias habiles del mes siguiente."""
    dates = idx.normalize()
    d64 = dates.values.astype("datetime64[D]")

    month_start = dates.to_period("M").to_timestamp(how="start")
    month_end = dates.to_period("M").to_timestamp(how="end")
    ms64 = month_start.values.astype("datetime64[D]")
    me64 = month_end.values.astype("datetime64[D]")

    last_bday64 = np.busday_offset(me64, 0, roll="backward")
    is_bday = np.is_busday(d64)

    # nro de dias habiles ya transcurridos desde el inicio del mes (0-indexado)
    bdays_from_start = np.busday_count(ms64, d64)
    # nro de dias habiles que faltan hasta el ultimo dia habil del mes (0 = es el ultimo)
    bdays_to_end = np.busday_count(d64, last_bday64)

    bdays_from_start = pd.Series(bdays_from_start, index=idx, dtype=float)
    bdays_to_end = pd.Series(bdays_to_end, index=idx, dtype=float)
    is_bday = pd.Series(is_bday, index=idx)

    es_primeros = is_bday & (bdays_from_start < dias_despues)
    es_ultimos = is_bday & (bdays_to_end < dias_antes)
    en_ventana = es_primeros | es_ultimos

    return en_ventana, bdays_from_start, bdays_to_end


def indicators(df, dias_antes, dias_despues, filtro_atr, stop_atr, horas_hold):
    high, low, close, open_ = df["high"], df["low"], df["close"], df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = tr.rolling(20, min_periods=20).mean()

    idx = df.index
    en_ventana, bdays_from_start, bdays_to_end = _ventana_mes(idx, dias_antes, dias_despues)

    dates = idx.normalize()
    date_key = pd.Series(dates, index=idx)

    # Open/cierre diario del dia habil anterior YA CERRADO: se agrega por dia y
    # luego se desplaza una posicion en la serie diaria antes de mapear de
    # vuelta a cada barra, de forma que ninguna barra recibe informacion de
    # su propio dia (ni de dias futuros), solo del dia previo ya completado.
    daily_open = df.groupby(date_key)["open"].first()
    daily_close = df.groupby(date_key)["close"].last()
    prev_day_open = date_key.map(daily_open.shift(1))
    prev_day_close = date_key.map(daily_close.shift(1))
    prev_day_move = prev_day_close - prev_day_open

    es_primera_barra_dia = date_key.ne(date_key.shift(1))
    es_primera_barra_dia.iloc[0] = True

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["en_ventana"] = en_ventana.astype(float)
    out["es_primera_barra_dia"] = es_primera_barra_dia.astype(float)
    out["bdays_from_start"] = bdays_from_start
    out["bdays_to_end"] = bdays_to_end
    out["prev_day_move"] = prev_day_move
    out["prev_day_move_atr"] = prev_day_move / atr
    return out


def generate_signals(df, dias_antes, dias_despues, filtro_atr, stop_atr, horas_hold):
    ind = indicators(df, dias_antes, dias_despues, filtro_atr, stop_atr, horas_hold)

    en_ventana_v = (ind["en_ventana"] > 0.5).values
    primera_v = (ind["es_primera_barra_dia"] > 0.5).values
    filtro_v = ind["prev_day_move_atr"].values
    atr_v = ind["atr"].values
    close_v = df["close"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False
            if close_v[i] <= stop_level:
                exit_now = True
            elif not en_ventana_v[i]:
                exit_now = True
            elif bars_held >= horas_hold:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                stop_level = -np.inf
            continue

        if en_ventana_v[i] and primera_v[i]:
            fv = filtro_v[i]
            av = atr_v[i]
            if not np.isnan(fv) and not np.isnan(av) and fv <= filtro_atr:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                stop_level = close_v[i] - stop_atr * av

    return entries, exits