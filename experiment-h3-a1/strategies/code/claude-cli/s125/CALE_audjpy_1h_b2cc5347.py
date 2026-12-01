import pandas as pd
import numpy as np

# Hora GMT (aproximada) del cierre de la última barra completa de la sesión
# americana anterior, usada como ancla del "retorno de la sesión previa
# completa". Es una constante estructural del mercado, no un parámetro libre.
SESSION_END_HOUR = 21
# Días de la semana con mayor densidad de flujo minorista de carry en yenes
# (martes=1, miércoles=2, jueves=3 con lunes=0). Evita lunes (gap de apertura)
# y viernes (reducción de riesgo de fin de semana).
CARRY_DAYS = (1, 2, 3)
# Ventana de ATR fija (no es un parámetro libre, es parte de la definición
# del indicador de volatilidad usado para el stop).
ATR_WINDOW = 24

PARAM_SPACE = {
    "hora_entrada": (1, 7, "int"),      # hora GMT de cierre de barra de entrada, dentro de 01:00-07:00
    "ret_min": (0.001, 0.03, "float"),  # umbral de retorno de sesión previa (fracción, ej. 0.01 = 1%)
    "hold_bars": (2, 12, "int"),        # barras que se mantiene la posición
    "stop_atr": (0.5, 4.0, "float"),    # múltiplo de ATR para el stop
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def _session_return_materialized(df):
    """Retorno cierre-a-cierre de la última sesión americana ya completada,
    disponible (ffill) en todas las barras posteriores hasta la siguiente
    actualización. Solo usa información pasada."""
    hour_series = pd.Series(df.index.hour, index=df.index)
    is_session_end = hour_series == SESSION_END_HOUR
    session_close_only = df["close"].where(is_session_end)
    session_close_valid = session_close_only.dropna()
    session_ret_valid = session_close_valid.pct_change()
    session_ret_full = session_ret_valid.reindex(df.index).ffill()
    return session_ret_full


def indicators(df, hora_entrada, ret_min, hold_bars, stop_atr):
    tr = _true_range(df)
    atr = tr.rolling(window=ATR_WINDOW, min_periods=ATR_WINDOW).mean()

    sess_ret_full = _session_return_materialized(df)

    hour_series = pd.Series(df.index.hour, index=df.index)
    dow_series = pd.Series(df.index.dayofweek, index=df.index)

    in_window = (hour_series == hora_entrada).astype(int)
    in_carry_days = dow_series.isin(CARRY_DAYS).astype(int)
    margin_ret = sess_ret_full - (-ret_min)  # distancia continua al umbral

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["session_return_prev"] = sess_ret_full
    out["margin_ret"] = margin_ret
    out["hour"] = hour_series
    out["dayofweek"] = dow_series
    out["in_entry_hour"] = in_window
    out["in_carry_days"] = in_carry_days
    out["hold_bars_param"] = hold_bars
    out["stop_atr_param"] = stop_atr
    return out


def generate_signals(df, hora_entrada, ret_min, hold_bars, stop_atr):
    tr = _true_range(df)
    atr = tr.rolling(window=ATR_WINDOW, min_periods=ATR_WINDOW).mean()

    sess_ret_full = _session_return_materialized(df)

    hour_series = pd.Series(df.index.hour, index=df.index)
    dow_series = pd.Series(df.index.dayofweek, index=df.index)

    cond_hour = hour_series == hora_entrada
    cond_day = dow_series.isin(CARRY_DAYS)
    cond_ret = sess_ret_full >= -ret_min  # NaN se evalúa como False, correcto (aún no materializado)

    raw_entry = (cond_hour & cond_day & cond_ret).to_numpy()

    close_arr = df["close"].to_numpy()
    low_arr = df["low"].to_numpy()
    atr_arr = atr.to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_level = entry_price - stop_atr * entry_atr
            hit_stop = (not np.isnan(stop_level)) and (low_arr[i] <= stop_level)
            time_exit = bars_held >= hold_bars
            if hit_stop or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                entry_price = 0.0
                entry_atr = 0.0
        else:
            if raw_entry[i] and not np.isnan(atr_arr[i]):
                entries_arr[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits