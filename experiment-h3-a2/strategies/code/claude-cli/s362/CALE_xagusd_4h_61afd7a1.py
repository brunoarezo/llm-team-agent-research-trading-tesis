import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_objetivo": (0, 4, "int"),
    "hold_bars": (3, 12, "int"),
    "stop_sigma": (1.0, 4.0, "float"),
    "usar_filtro_confirmacion": (0, 1, "int"),
    "vol_lookback": (60, 180, "int"),
}


def indicators(df, dia_objetivo, hold_bars, stop_sigma, usar_filtro_confirmacion, vol_lookback):
    close = df["close"]

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_target_day = (dow == dia_objetivo)

    # última barra de 4h de cada día = la barra donde el dia cambia en la siguiente
    next_dow = dow.shift(-0)  # placeholder, calculado abajo sin mirar futuro
    # identificar el cambio de día comparando con la barra anterior (pasado -> presente)
    day_id = dow.copy()
    day_change = (dow != dow.shift(1))  # True en la primera barra de un nuevo día (usa pasado)

    # último close conocido del día anterior (close de la barra previa al cambio de día)
    prev_day_last_close = close.shift(1).where(day_change, np.nan).ffill()
    # close del día objetivo tal como se va conociendo (último valor visto de ese día)
    # retorno acumulado del día objetivo respecto al cierre del día hábil anterior,
    # calculado barra a barra sin mirar al futuro
    day_return = close / prev_day_last_close - 1.0

    returns_4h = close.pct_change()
    rolling_vol = returns_4h.rolling(vol_lookback, min_periods=max(10, vol_lookback // 4)).std()

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["is_target_day"] = is_target_day.astype(int)
    out["day_change"] = day_change.astype(int)
    out["day_return"] = day_return
    out["rolling_vol_4h"] = rolling_vol
    return out


def generate_signals(df, dia_objetivo, hold_bars, stop_sigma, usar_filtro_confirmacion, vol_lookback):
    close = df["close"]
    n = len(df)

    ind = indicators(df, dia_objetivo, hold_bars, stop_sigma, usar_filtro_confirmacion, vol_lookback)
    dow = ind["dow"]
    day_change = ind["day_change"].astype(bool)
    day_return = ind["day_return"]
    rolling_vol = ind["rolling_vol_4h"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # La última barra del día objetivo es la barra inmediatamente anterior
    # a un cambio de día (day_change=True) donde el día que termina es dia_objetivo.
    # Como day_change marca la PRIMERA barra del día nuevo, la barra anterior
    # (índice i-1) es la última del día que terminó, y esa barra tiene dow == dia_objetivo.
    dow_vals = dow.values
    day_change_vals = day_change.values
    day_return_vals = day_return.values

    entry_idx = []
    for i in range(1, n):
        if day_change_vals[i] and dow_vals[i - 1] == dia_objetivo:
            # la barra i es la primera posterior al cierre del día objetivo -> entrada
            if usar_filtro_confirmacion == 1:
                ret_val = day_return_vals[i - 1]
                if not (isinstance(ret_val, float) and not math.isnan(ret_val) and ret_val < 0):
                    continue
            entry_idx.append(i)

    in_position = False
    entry_price = 0.0
    bars_since_entry = 0
    stop_level = -np.inf

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    entry_set = set(entry_idx)
    close_vals = close.values
    vol_vals = rolling_vol.values

    for i in range(n):
        if not in_position and i in entry_set:
            entries_arr[i] = True
            in_position = True
            entry_price = close_vals[i]
            bars_since_entry = 0
            vol_at_entry = vol_vals[i]
            if isinstance(vol_at_entry, float) and not math.isnan(vol_at_entry):
                stop_level = entry_price * (1.0 - stop_sigma * vol_at_entry)
            else:
                stop_level = -np.inf
            continue

        if in_position:
            bars_since_entry += 1
            hit_stop = close_vals[i] <= stop_level
            hit_time = bars_since_entry >= hold_bars
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                stop_level = -np.inf

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits