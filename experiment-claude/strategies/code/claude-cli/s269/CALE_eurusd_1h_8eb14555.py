import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 20, "int"),
    "umbral_ret": (-0.0050, 0.0010, "float"),
    "hold_bars": (2, 12, "int"),
    "lookback_n": (5, 40, "int"),
}


def _session_return_prev_day(df):
    """Retorno cierre-a-cierre de la sesion (dia calendario) previa, ya
    materializado en el momento en que se evalua cada barra."""
    day = pd.Series(df.index.date, index=df.index)
    close = df["close"]

    # Ultimo close de cada dia calendario (cierre de sesion).
    last_close_per_day = close.groupby(day).last()
    # Se desplaza un dia: al llegar el dia D solo conocemos el cierre de D-1
    # (y anteriores), nunca el de D todavia en curso.
    prev_day_close = last_close_per_day.shift(1)
    prev_prev_day_close = last_close_per_day.shift(2)

    ret_by_day = (prev_day_close - prev_prev_day_close) / prev_prev_day_close

    # Mapear ese retorno (conocido solo tras cerrar D-1) a todas las barras
    # del dia D. Como el mapeo se hace por el dia calendario de la propia
    # barra y el valor proviene de dias estrictamente anteriores, no hay
    # fuga de informacion futura.
    ret_series = day.map(ret_by_day)
    ret_series.index = df.index
    return ret_series


def indicators(df, hora_entrada, umbral_ret, hold_bars, lookback_n):
    hour = pd.Series(df.index.hour, index=df.index)
    prev_session_ret = _session_return_prev_day(df)

    rolling_max_prev = df["close"].shift(1).rolling(
        window=lookback_n, min_periods=lookback_n
    ).max()

    is_entry_hour = (hour == hora_entrada).astype(int)
    weak_prev_session = (prev_session_ret < umbral_ret).astype(int)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["prev_session_ret"] = prev_session_ret
    out["rolling_max_prev"] = rolling_max_prev
    out["is_entry_hour"] = is_entry_hour
    out["weak_prev_session"] = weak_prev_session
    return out


def generate_signals(df, hora_entrada, umbral_ret, hold_bars, lookback_n):
    ind = indicators(df, hora_entrada, umbral_ret, hold_bars, lookback_n)

    entries = (ind["is_entry_hour"] == 1) & (ind["weak_prev_session"] == 1)
    entries = entries & ind["prev_session_ret"].notna()
    entries = entries.fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    rolling_max_prev = ind["rolling_max_prev"].to_numpy()
    entries_arr = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            target_reached = (
                not np.isnan(rolling_max_prev[entry_idx])
                and close[i] > rolling_max_prev[entry_idx]
            )
            if bars_held >= hold_bars or target_reached:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits