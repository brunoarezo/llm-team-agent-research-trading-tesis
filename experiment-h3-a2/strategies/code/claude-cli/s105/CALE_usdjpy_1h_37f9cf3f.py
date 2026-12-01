import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drift_k": (0.1, 1.5, "float"),
    "atr_n": (5, 30, "int"),
    "ma_n": (5, 40, "int"),
    "stop_k": (0.3, 2.5, "float"),
}


def _session_hour(index):
    # Se asume que el índice ya viene en hora de Tokio (JST), tal como
    # exige el enunciado de la estrategia (bróker convertido a Tokio).
    return index.hour


def indicators(df, drift_k, atr_n, ma_n, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour = pd.Series(_session_hour(df.index), index=df.index)
    date = pd.Series(df.index.date, index=df.index)

    # True Range y ATR (sin datos futuros: usa shift(1) del close previo)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Media móvil de referencia de tendencia
    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    # Retorno log desde el cierre de las 17:00 JST del día anterior.
    # Se localiza la última barra de las 17:00 JST vista hasta el momento
    # (sin mirar al futuro) y se guarda su close como referencia "overnight".
    is_1700 = hour == 17
    ref_close = close.where(is_1700).ffill()
    # La referencia debe pertenecer estrictamente a una fecha anterior a la
    # barra actual, para no usar el propio cierre de 17:00 del mismo día
    # como si ya estuviera disponible antes de tiempo (no aplica en la
    # práctica ya que 17:00 < 07:00 no ocurre el mismo día, pero se refuerza
    # excluyendo cuando la fecha de la referencia coincide con hoy y la hora
    # actual es anterior a las 17:00).
    ref_date = pd.Series(np.nan, index=df.index)
    last_ref_date = None
    ref_dates = []
    current_date_of_ref = pd.Series(date.values, index=df.index).where(is_1700).ffill()
    ref_date = current_date_of_ref

    overnight_logret = np.log(close / ref_close)
    # invalidar donde la referencia es del mismo día (aún no ha pasado 17:00
    # del día anterior) o no existe
    valid_ref = ref_date.notna() & (ref_date != date)
    overnight_logret = overnight_logret.where(valid_ref, np.nan)

    # Umbral de drift permitido a la baja: -drift_k * ATR expresado en
    # unidades de retorno log aproximado dividiendo por el precio de
    # referencia.
    drift_threshold = -drift_k * atr / ref_close.replace(0, np.nan)

    ind = pd.DataFrame(
        {
            "hour": hour,
            "atr": atr,
            "ma": ma,
            "overnight_logret": overnight_logret,
            "drift_threshold": drift_threshold,
            "close_above_ma": (close > ma).astype(float),
            "not_debil_agresiva": (overnight_logret > drift_threshold).astype(float),
        },
        index=df.index,
    )
    return ind


def generate_signals(df, drift_k, atr_n, ma_n, stop_k):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, drift_k, atr_n, ma_n, stop_k)
    hour = ind["hour"]

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    is_weekday = weekday <= 4

    is_entry_hour = hour == 7
    condicion_drift = ind["overnight_logret"] > ind["drift_threshold"]
    condicion_tendencia = close > ind["ma"]

    entries = (
        is_entry_hour
        & is_weekday
        & condicion_drift
        & condicion_tendencia
        & ind["atr"].notna()
        & ind["ma"].notna()
        & ind["overnight_logret"].notna()
    )
    entries = entries.fillna(False)

    # --- Construcción de salidas ---
    # Salida por tiempo: cierre de la barra de las 11:00 JST.
    exit_time = hour == 11

    # Salida por stop: precio cae por debajo del mínimo de la barra de
    # entrada menos stop_k * ATR de esa barra. Se rastrea la posición
    # abierta hacia adelante, barra a barra, sin usar información futura.
    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    stop_level = np.nan
    entry_low = np.nan
    atr_vals = ind["atr"].values
    low_vals = low.values
    entries_vals = entries.values
    exit_time_vals = exit_time.values
    idx = df.index

    for i in range(n):
        if in_position:
            # comprobar stop con el low de la barra actual
            if low_vals[i] < stop_level:
                exits.iloc[i] = True
                in_position = False
            elif exit_time_vals[i]:
                exits.iloc[i] = True
                in_position = False

        if entries_vals[i] and not in_position:
            in_position = True
            entry_low = low_vals[i]
            atr_now = atr_vals[i]
            stop_level = entry_low - stop_k * atr_now

    return entries, exits