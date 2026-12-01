import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_max_atr": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "hora_entrada": (12, 15, "int"),
}


def _session_day(index):
    return pd.Series(index.date, index=index)


def indicators(df, rango_max_atr, atr_n, hora_entrada):
    day = _session_day(df.index)

    # True range para ATR diario, calculado sobre datos intradía agregados
    # a nivel de barra (aprox. usando la propia barra 1h como proxy de rango)
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)

    # ATR diario aproximado: promedio móvil del TR horario multiplicado
    # por el número aproximado de barras por día para llevarlo a escala diaria,
    # pero para mantenerlo simple y causal usamos un rolling de TR de atr_n
    # periodos (en barras horarias) como proxy del "ATR diario" en la misma escala
    # de precio que el rango acumulado intradía.
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Rango de la sesión en curso ya cerrado: max-min de las barras previas
    # del mismo día (sin incluir la barra actual), calculado de forma causal
    # con expanding dentro de cada grupo de día, shifteado 1 barra.
    grp = df.groupby(day)
    running_high = grp["high"].cummax()
    running_low = grp["low"].cummin()
    prev_running_high = running_high.groupby(day).shift(1)
    prev_running_low = running_low.groupby(day).shift(1)
    session_range_closed = (prev_running_high - prev_running_low)

    ind = pd.DataFrame(index=df.index)
    ind["tr"] = tr
    ind["atr"] = atr
    ind["session_range_closed"] = session_range_closed
    ind["range_over_atr"] = session_range_closed / atr
    return ind


def generate_signals(df, rango_max_atr, atr_n, hora_entrada):
    ind = indicators(df, rango_max_atr, atr_n, hora_entrada)

    day = _session_day(df.index)
    hours = pd.Series(df.index.hour, index=df.index)

    # Última barra completa antes del cierre: la barra cuya hora coincide
    # con hora_entrada (parametrizable, cerca del cierre de la sesión regular).
    is_last_bar = hours == hora_entrada

    # Filtro de shock: el rango de sesión ya cerrado no debe exceder
    # rango_max_atr veces el ATR. Si no hay suficiente historia (NaN),
    # no se opera.
    range_ok = ind["range_over_atr"] <= rango_max_atr
    has_data = ind["range_over_atr"].notna()

    entries = is_last_bar & range_ok & has_data
    entries = entries.fillna(False)

    # Salida: primera barra de la sesión siguiente. Se detecta como la
    # primera barra cuyo día difiere del día de la barra anterior
    # (apertura de una nueva sesión), usando solo información ya conocida
    # al cerrar esa barra (el propio cambio de día es causal).
    day_series = pd.Series(day.values, index=df.index)
    is_new_session_open = day_series != day_series.shift(1)
    is_new_session_open.iloc[0] = False

    exits = is_new_session_open.fillna(False)

    return entries, exits