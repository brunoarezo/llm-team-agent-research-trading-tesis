import numpy as np
import pandas as pd

# --- Parametros libres ---------------------------------------------------
PARAM_SPACE = {
    "n_sesiones": (5, 60, "int"),     # nº sesiones europeas para la vol. de referencia
    "q": (0.3, 3.0, "float"),         # nº de desviaciones tipicas que debe superar Rd
    "h_sesiones": (1, 10, "int"),     # nº de sesiones europeas que se mantiene la posicion
}

# Definicion fija de la sesion europea (parte del propio diseno, no es un
# parametro libre porque no es lo que se quiere optimizar sino la definicion
# de la unidad de medida "sesion europea").
_EURO_START_HOUR = 7
_EURO_END_HOUR = 17


def _daily_sessions(df, n_sesiones, q, h_sesiones):
    """Agrega el DataFrame de barras de 2h en sesiones europeas cerradas y
    calcula, por sesion, el rendimiento Rd, el volumen Vd, la desviacion
    tipica de referencia y las senales de entrada/salida a nivel de dia.

    Todo lo que se usa para decidir el dia d se calcula exclusivamente con
    barras ya cerradas hasta el cierre de la sesion europea del dia d
    (ninguna estadistica usa barras del dia d+1 en adelante).
    """
    idx = df.index
    hours = idx.hour
    is_euro = (hours >= _EURO_START_HOUR) & (hours < _EURO_END_HOUR)

    day_key = pd.Series(idx.normalize(), index=idx)
    prev_close = df["close"].shift(1)  # cierre de la barra inmediatamente anterior

    ts_all = pd.Series(idx, index=idx)
    first_ts_all = ts_all.groupby(day_key).first()  # primera barra de cada dia (para entradas)

    euro_idx = idx[is_euro]
    if len(euro_idx) == 0:
        empty_daily = pd.DataFrame(columns=["R", "V"])
        empty_bool = pd.Series([], dtype=bool)
        return {
            "daily": empty_daily,
            "actual_entry": empty_bool,
            "exit_flag": empty_bool,
            "first_ts_all": first_ts_all,
            "last_ts_euro": pd.Series([], dtype="datetime64[ns]"),
        }

    euro_day = day_key[is_euro]
    euro_close = df["close"][is_euro]
    euro_vol = df["volume"][is_euro]
    euro_prev_close = prev_close[is_euro]
    ts_euro = pd.Series(euro_idx, index=euro_idx)

    last_close = euro_close.groupby(euro_day).last()
    vol_sum = euro_vol.groupby(euro_day).sum()
    # cierre previo a la sesion = valor de prev_close en la PRIMERA barra euro del dia
    pre_close = euro_prev_close.groupby(euro_day).first()
    last_ts_euro = ts_euro.groupby(euro_day).last()

    daily = pd.DataFrame({"R": last_close - pre_close, "V": vol_sum}).sort_index()
    last_ts_euro = last_ts_euro.reindex(daily.index)

    R = daily["R"]
    V = daily["V"]
    R_prev = R.shift(1)          # R(d-1)
    V_prev = V.shift(1)          # V(d-1)
    # desviacion tipica de las ultimas n_sesiones ANTERIORES a d (no incluye Rd)
    std_prev = R.shift(1).rolling(n_sesiones, min_periods=n_sesiones).std()

    cond_two_up = (R > 0) & (R_prev > 0)
    cond_vol_up = V > V_prev
    cond_magnitude = R.abs() > (q * std_prev)

    entry_trigger = (cond_two_up & cond_vol_up & cond_magnitude).fillna(False)
    # la senal calculada al cierre de d se ejecuta en la apertura de d+1
    entry_flags = entry_trigger.shift(1).fillna(False).astype(bool)

    n = len(daily)
    actual_entry = np.zeros(n, dtype=bool)
    exit_flag = np.zeros(n, dtype=bool)

    in_position = False
    days_held = 0
    R_values = R.values
    entry_flags_values = entry_flags.values

    for i in range(n):
        if (not in_position) and entry_flags_values[i]:
            in_position = True
            days_held = 0
            actual_entry[i] = True

        if in_position:
            days_held += 1
            r_today = R_values[i]
            broke_down = (not np.isnan(r_today)) and (r_today < 0)
            if broke_down or days_held >= h_sesiones:
                exit_flag[i] = True
                in_position = False

    return {
        "daily": daily,
        "actual_entry": pd.Series(actual_entry, index=daily.index),
        "exit_flag": pd.Series(exit_flag, index=daily.index),
        "first_ts_all": first_ts_all,
        "last_ts_euro": last_ts_euro,
    }


def _bar_level_ffill(daily_series, anchor_ts, bar_index):
    """Publica el valor de una serie diaria en la barra donde se conoce
    (cierre de la sesion europea correspondiente) y lo propaga hacia
    adelante (ffill) hasta que se conozca el siguiente valor. Nunca se usa
    informacion de barras futuras: el valor solo se propaga desde el pasado.
    """
    out = pd.Series(np.nan, index=bar_index)
    valid = anchor_ts.dropna()
    common = valid.index.intersection(daily_series.index)
    if len(common) > 0:
        out.loc[valid.loc[common].values] = daily_series.loc[common].values
    return out.ffill()


def indicators(df, n_sesiones, q, h_sesiones):
    info = _daily_sessions(df, n_sesiones, q, h_sesiones)
    daily = info["daily"]
    last_ts_euro = info["last_ts_euro"]

    if daily.empty:
        cols = ["session_return", "session_volume", "session_return_std_prev",
                "entry_trigger_raw"]
        return pd.DataFrame(np.nan, index=df.index, columns=cols)

    R = daily["R"]
    V = daily["V"]
    std_prev = R.shift(1).rolling(n_sesiones, min_periods=n_sesiones).std()
    entry_trigger = (
        (R > 0) & (R.shift(1) > 0) & (V > V.shift(1)) & (R.abs() > (q * std_prev))
    ).fillna(False).astype(float)

    out = pd.DataFrame(index=df.index)
    out["session_return"] = _bar_level_ffill(R, last_ts_euro, df.index)
    out["session_volume"] = _bar_level_ffill(V, last_ts_euro, df.index)
    out["session_return_std_prev"] = _bar_level_ffill(std_prev, last_ts_euro, df.index)
    out["entry_trigger_raw"] = _bar_level_ffill(entry_trigger, last_ts_euro, df.index)
    return out


def generate_signals(df, n_sesiones, q, h_sesiones):
    info = _daily_sessions(df, n_sesiones, q, h_sesiones)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    daily = info["daily"]
    if daily.empty:
        return entries, exits

    first_ts_all = info["first_ts_all"]
    last_ts_euro = info["last_ts_euro"]
    actual_entry = info["actual_entry"]
    exit_flag = info["exit_flag"]

    entry_days = daily.index[actual_entry.values]
    entry_ts = first_ts_all.reindex(entry_days).dropna()
    entries.loc[entry_ts.values] = True

    exit_days = daily.index[exit_flag.values]
    exit_ts = last_ts_euro.reindex(exit_days).dropna()
    exits.loc[exit_ts.values] = True

    return entries, exits