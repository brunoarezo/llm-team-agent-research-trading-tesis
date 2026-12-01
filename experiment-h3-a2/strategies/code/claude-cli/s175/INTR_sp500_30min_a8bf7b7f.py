import pandas as pd
import numpy as np

# La sesión americana de SP500 en barras de 30min cierra a las 16:00 (hora de
# mercado). Se usa como constante de calendario (no como parámetro libre)
# porque es un hecho institucional del instrumento, no un valor a optimizar.
_SESSION_CLOSE_MINUTE = 16 * 60  # 16:00 -> minutos desde medianoche
_BAR_MINUTES = 30

PARAM_SPACE = {
    "entry_bars": (1, 8, "int"),      # nº de barras de 30min antes del cierre para entrar
    "dow_start": (0, 4, "int"),       # día de semana inicial del conjunto objetivo (0=lunes..4=viernes)
    "dow_len": (1, 3, "int"),         # nº de días consecutivos (desde dow_start) incluidos en el conjunto
    "dd_floor": (0.0, 0.06, "float"), # caída máxima admitida en la sesión hasta el momento de entrada
    "stop_pct": (0.005, 0.05, "float"),  # stop-loss intradía, % bajo el precio de entrada
}


def indicators(df, entry_bars, dow_start, dow_len, dd_floor, stop_pct):
    """
    Valores continuos/intermedios usados por generate_signals. Todo se calcula
    a partir de la propia marca temporal de la barra y de barras ya cerradas
    (nunca de barras futuras).
    """
    idx = df.index
    close = df["close"]
    open_ = df["open"]

    # Fecha de sesión (solo la parte de fecha de la propia marca temporal).
    sess_date = pd.Series(idx.date, index=idx)

    # Minuto del día de la propia barra (dato ya conocido en el instante en
    # que la barra cierra: no depende de barras futuras ni del tamaño total
    # de la sesión).
    minute_of_day = idx.hour * 60 + idx.minute
    minute_of_day = pd.Series(minute_of_day, index=idx)

    # Barras que faltan hasta el cierre de sesión, calculado contra la hora
    # de cierre FIJA del mercado (16:00), no contra el máximo observado ese
    # día (eso sí sería mirar al futuro). Se redondea porque el desfase
    # entre el minuto de la barra y el cierre es múltiplo de 30 salvo
    # jornadas irregulares.
    bars_from_close = ((_SESSION_CLOSE_MINUTE - minute_of_day) / _BAR_MINUTES).round()
    bars_from_close = bars_from_close.clip(lower=0)

    is_last_bar = (bars_from_close <= 0).astype(int)

    weekday = pd.Series(idx.dayofweek, index=idx)

    # Precio de apertura de la primera barra de la sesión. transform('first')
    # es seguro aquí: para cualquier barra de un día dado, el valor devuelto
    # es el open de la barra MÁS ANTIGUA de ese día, que ya ocurrió (es <=
    # la marca temporal de la barra actual), nunca una barra posterior.
    session_open = open_.groupby(sess_date).transform("first")
    session_return = close / session_open - 1.0

    # Bandera continua (0/1) de la condición de entrada, solo con
    # información pasada/actual.
    target_days = {(dow_start + i) % 5 for i in range(dow_len)}
    is_target_day = weekday.isin(target_days).astype(int)
    dd_ok = (session_return > -dd_floor).astype(int)
    timing_ok = (bars_from_close == entry_bars).astype(int)
    raw_entry = (is_target_day * dd_ok * timing_ok).astype(int)

    # Precio de entrada: se fija en la barra de entrada y se propaga hacia
    # adelante SOLO dentro del mismo día (ffill no usa valores futuros, solo
    # el último valor no nulo ya observado).
    entry_price_raw = pd.Series(np.where(raw_entry == 1, close.values, np.nan), index=idx)
    entry_price = entry_price_raw.groupby(sess_date).ffill()
    stop_level = entry_price * (1.0 - stop_pct)

    out = pd.DataFrame(index=idx)
    out["minute_of_day"] = minute_of_day
    out["bars_from_close"] = bars_from_close
    out["is_last_bar"] = is_last_bar
    out["weekday"] = weekday
    out["session_return"] = session_return
    out["raw_entry"] = raw_entry
    out["entry_price"] = entry_price
    out["stop_level"] = stop_level
    return out


def generate_signals(df, entry_bars, dow_start, dow_len, dd_floor, stop_pct):
    ind = indicators(df, entry_bars, dow_start, dow_len, dd_floor, stop_pct)
    close = df["close"]

    entries = ind["raw_entry"] == 1

    in_position = ind["entry_price"].notna()
    stop_hit = in_position & (close < ind["stop_level"])
    forced_close = ind["is_last_bar"] == 1

    exits = (forced_close | stop_hit) & in_position

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits