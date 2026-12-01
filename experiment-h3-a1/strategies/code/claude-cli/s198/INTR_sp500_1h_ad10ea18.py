import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (12, 20, "int"),   # hora de cierre de la barra 1h candidata a entrada (hora local del mercado)
    "ret_min": (0.0, 3.0, "float"),    # umbral de retorno intradía acumulado, en desviaciones típicas
    "vol_lookback": (10, 40, "int"),   # nº de días previos para la volatilidad del retorno de sesión
    "hold_bars": (1, 5, "int"),        # barras de 1h que se mantiene la posición
    "stop_atr": (0.5, 4.0, "float"),   # stop en múltiplos de ATR(20) desde el precio de entrada
}


def _session_pieces(df):
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        idx = pd.to_datetime(idx)
    day_key = pd.Series(idx.normalize(), index=df.index)

    # apertura de la sesión (primera barra del día) -> conocida desde el
    # inicio del día, no supone mirar al futuro dentro de la jornada.
    session_open = df.groupby(day_key)["open"].transform("first")
    session_ret = (df["close"] - session_open) / session_open
    return day_key, session_ret


def indicators(df, hora_entrada, ret_min, vol_lookback, hold_bars, stop_atr):
    day_key, session_ret = _session_pieces(df)

    # retorno final de cada sesión (constante dentro del día una vez cerrada
    # la última barra de esa sesión).
    daily_final_ret = session_ret.groupby(day_key).transform("last")
    # una fila por día para poder calcular la volatilidad entre sesiones
    daily_unique = daily_final_ret.groupby(day_key).first()

    min_p = max(5, vol_lookback // 2)
    daily_std = daily_unique.rolling(vol_lookback, min_periods=min_p).std()
    # se desplaza un día: el umbral de hoy solo puede usar sesiones ya
    # completadas y cerradas antes de que empezara la sesión actual.
    daily_std_prev = daily_std.shift(1)

    vol_std = day_key.map(daily_std_prev)
    vol_std.index = df.index

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=10).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    weekday = pd.Series(df.index.dayofweek, index=df.index)  # lunes=0 ... domingo=6

    out = pd.DataFrame(index=df.index)
    out["session_ret"] = session_ret
    out["vol_std"] = vol_std
    out["threshold"] = ret_min * vol_std
    out["atr20"] = atr20
    out["hour"] = hour
    out["weekday"] = weekday
    return out


def generate_signals(df, hora_entrada, ret_min, vol_lookback, hold_bars, stop_atr):
    ind = indicators(df, hora_entrada, ret_min, vol_lookback, hold_bars, stop_atr)

    is_entry_hour = ind["hour"] == hora_entrada
    is_tue_thu = ind["weekday"].isin([1, 2, 3])  # martes, miércoles, jueves
    vol_ok = ind["vol_std"].notna() & (ind["vol_std"] > 0)
    dir_ok = vol_ok & (ind["session_ret"] > ind["threshold"])

    entries = (is_entry_hour & is_tue_thu & dir_ok).fillna(False)

    n = len(df)
    close_arr = df["close"].to_numpy()
    atr_arr = ind["atr20"].to_numpy()
    entries_arr = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    entry_pos = -1

    for i in range(n):
        if not in_position:
            if entries_arr[i] and not math.isnan(atr_arr[i]):
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                entry_pos = i
        else:
            bars_held = i - entry_pos
            stop_level = entry_price - stop_atr * entry_atr
            hit_stop = close_arr[i] <= stop_level
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False

    exits = pd.Series(exits_arr, index=df.index)
    entries = entries.astype(bool)
    return entries, exits