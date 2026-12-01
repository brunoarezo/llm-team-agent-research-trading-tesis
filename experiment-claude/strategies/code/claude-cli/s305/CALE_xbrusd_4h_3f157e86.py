import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_umbral": (0, 3, "int"),
    "umbral_ret": (-0.02, 0.0, "float"),
    "ma_filtro": (10, 100, "int"),
    "hold_bars": (4, 24, "int"),
    "stop_n": (3, 20, "int"),
}


def _session_close(df):
    # Última barra cerrada de cada día hábil, propagada hacia adelante
    # sin usar información futura: para cada barra, el cierre de sesión
    # vigente es el cierre de la última barra del día anterior completo.
    day = df.index.normalize()
    day_change = day.to_series().ne(day.to_series().shift(1)).values
    # Cierre de la última barra observada del día ANTERIOR completo:
    # se construye tomando el close en cada cambio de día (el close de la
    # última barra del día previo, disponible ya al abrir el nuevo día).
    prev_day_last_close = pd.Series(np.nan, index=df.index)
    last_close_seen = np.nan
    current_day = None
    vals = df["close"].values
    days = day.values
    out = np.empty(len(df))
    out[:] = np.nan
    day_last_close_map = {}
    # Primero calculamos el último close de cada día (conocido solo al
    # terminar ese día, es decir, disponible desde la primera barra del
    # día siguiente).
    tmp = pd.Series(vals, index=days)
    last_close_by_day = tmp.groupby(level=0).last()
    day_index = pd.Series(days)
    # Para cada barra, el "cierre de sesión previa completa" es el último
    # close del día hábil anterior al día de la barra actual.
    unique_days = last_close_by_day.index
    day_pos = {d: i for i, d in enumerate(unique_days)}
    for i, d in enumerate(days):
        pos = day_pos[d]
        if pos == 0:
            out[i] = np.nan
        else:
            out[i] = last_close_by_day.iloc[pos - 1]
    return pd.Series(out, index=df.index), last_close_by_day, day_pos, days


def indicators(df, dia_umbral, umbral_ret, ma_filtro, hold_bars, stop_n):
    close = df["close"]
    low = df["low"]

    prev_session_close, last_close_by_day, day_pos, days = _session_close(df)

    # Cierre de la sesión anterior a la sesión previa (dos días hábiles
    # atrás), para calcular el retorno de la última sesión completa.
    prev_prev_close = np.empty(len(df))
    prev_prev_close[:] = np.nan
    unique_days = last_close_by_day.index
    for i, d in enumerate(days):
        pos = day_pos[d]
        if pos >= 2:
            prev_prev_close[i] = last_close_by_day.iloc[pos - 2]
    prev_prev_close = pd.Series(prev_prev_close, index=df.index)

    prev_session_ret = (prev_session_close - prev_prev_close) / prev_prev_close

    ma = close.rolling(ma_filtro, min_periods=ma_filtro).mean()

    weekday = pd.Series(df.index.dayofweek, index=df.index)

    support = low.shift(1).rolling(stop_n, min_periods=stop_n).min()

    out = pd.DataFrame(index=df.index)
    out["prev_session_close"] = prev_session_close
    out["prev_prev_session_close"] = prev_prev_close
    out["prev_session_ret"] = prev_session_ret
    out["ma_filtro"] = ma
    out["weekday"] = weekday
    out["support_level"] = support
    return out


def generate_signals(df, dia_umbral, umbral_ret, ma_filtro, hold_bars, stop_n):
    ind = indicators(df, dia_umbral, umbral_ret, ma_filtro, hold_bars, stop_n)
    close = df["close"]
    weekday = ind["weekday"]

    weakness = ind["prev_session_ret"] < umbral_ret
    structural_ok = close > ind["ma_filtro"]
    day_ok = weekday <= dia_umbral

    entry_cond = day_ok & weakness & structural_ok & ind["prev_session_ret"].notna() & ind["ma_filtro"].notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    support_at_entry = np.nan

    close_vals = close.values
    weekday_vals = weekday.values
    support_vals = ind["support_level"].values
    entry_cond_vals = entry_cond.values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                support_at_entry = support_vals[i]
        else:
            bars_held = i - entry_idx
            stop_hit = (not np.isnan(support_at_entry)) and (close_vals[i] < support_at_entry)
            time_exit = bars_held >= hold_bars
            friday_exit = weekday_vals[i] == 4
            if stop_hit or time_exit or friday_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                support_at_entry = np.nan

    return entries, exits