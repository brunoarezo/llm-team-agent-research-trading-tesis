import pandas as pd
import numpy as np

PARAM_SPACE = {
    "take_pct": (1.0, 6.0, "float"),
    "min_bars_week": (8, 16, "int"),
}

def _session_positions(df):
    # Posición ordinal (0-based) de cada barra dentro de su semana ISO,
    # calculada únicamente con información pasada/actual (no futura).
    weekkey = df.index.isocalendar().year.astype(str) + "-W" + df.index.isocalendar().week.astype(str)
    pos = weekkey.groupby(weekkey).cumcount()
    return weekkey, pos

def indicators(df, take_pct, min_bars_week):
    weekkey, pos = _session_positions(df)
    dow = df.index.dayofweek  # 0=lunes, 1=martes, 3=jueves

    # Retorno acumulado desde el inicio de la semana hasta la barra actual (inclusive),
    # usando solo datos ya observados.
    close = df["close"]
    week_first_close = close.groupby(weekkey).transform("first")
    cum_ret_week = close / week_first_close.shift(0) - 1.0
    # ajuste: comparar contra el cierre previo al inicio de semana no está disponible,
    # así que usamos el retorno relativo al primer cierre de la semana como proxy
    # continuo del "retorno acumulado lunes+martes".
    cum_ret_week = cum_ret_week.fillna(0.0)

    # Conteo de barras vistas en la semana hasta ahora (para saber si hay
    # suficiente historia intradía y detectar si la semana es "completa" tipo 4h).
    bars_seen = pos + 1

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["week_bar_pos"] = pos
    out["bars_seen_week"] = bars_seen
    out["cum_ret_week"] = cum_ret_week
    return out

def generate_signals(df, take_pct, min_bars_week):
    ind = indicators(df, take_pct, min_bars_week)
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dow = ind["dow"].values
    weekkey, pos = _session_positions(df)
    weekkey_vals = weekkey.values
    cum_ret_week = ind["cum_ret_week"].values
    bars_seen = ind["bars_seen_week"].values
    close = df["close"].values

    in_pos = False
    entry_price = 0.0
    entry_weekkey = None
    entry_hour_pos_in_day = None  # posición de la barra dentro del día (para alinear con jueves)

    # posición de la barra dentro del día (0..N-1 barras de 4h por día)
    day_key = df.index.date
    day_key_series = pd.Series(day_key, index=df.index)
    day_pos = day_key_series.groupby(day_key_series).cumcount().values

    for i in range(n):
        if not in_pos:
            # Señal de entrada: barra de martes, ya cerrada, con suficiente
            # historia semanal, y retorno acumulado lunes+martes negativo.
            is_tuesday = (dow[i] == 1)
            enough_history = bars_seen[i] >= min_bars_week
            neg_ret = cum_ret_week[i] < 0.0
            if is_tuesday and enough_history and neg_ret:
                entries.iloc[i] = True
                in_pos = True
                entry_price = close[i]
                entry_weekkey = weekkey_vals[i]
                entry_hour_pos_in_day = day_pos[i]
        else:
            # Take profit intrabarra (con el cierre disponible en la barra actual)
            ret_since_entry = close[i] / entry_price - 1.0
            hit_take = ret_since_entry >= (take_pct / 100.0)

            # Salida programada: primera barra de jueves de la MISMA semana que
            # alcance o supere la posición horaria de la entrada.
            same_week = (weekkey_vals[i] == entry_weekkey)
            is_thursday = (dow[i] == 3)
            reached_hour = day_pos[i] >= entry_hour_pos_in_day
            scheduled_exit = same_week and is_thursday and reached_hour

            # Salvaguarda: si la semana ya avanzó más allá del jueves sin cierre
            # (p. ej. datos faltantes), forzamos salida en viernes también.
            is_friday = (dow[i] == 4)
            forced_exit = same_week and is_friday

            if hit_take or scheduled_exit or forced_exit:
                exits.iloc[i] = True
                in_pos = False
                entry_price = 0.0
                entry_weekkey = None
                entry_hour_pos_in_day = None

    return entries, exits