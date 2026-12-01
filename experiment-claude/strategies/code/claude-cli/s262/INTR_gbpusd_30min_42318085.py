import pandas as pd
import numpy as np

# Duración fija de la sesión de Londres que se modela (en horas).
# No es un parámetro libre: fija el tamaño de la ventana donde se
# evalúa la señal y se fuerza el cierre.
SESSION_LENGTH_HOURS = 8.0

PARAM_SPACE = {
    "london_open_hour": (5, 11, "int"),      # hora de servidor de apertura de Londres
    "leg_hours": (1, 4, "int"),              # horas tras la apertura donde se mide el tramo
    "ret_mult": (0.5, 3.0, "float"),         # múltiplo de la mediana histórica exigido
    "hold_bars": (2, 12, "int"),             # barras de 30min máximas en posición
    "lookback_sessions": (10, 40, "int"),    # nº de sesiones pasadas para la mediana
}


def _session_frame(df, london_open_hour):
    """Construye las columnas base de sesión, todas causales."""
    idx = df.index
    hour_frac = idx.hour + idx.minute / 60.0
    is_session = (hour_frac >= london_open_hour) & (hour_frac < london_open_hour + SESSION_LENGTH_HOURS)

    session_date = pd.Series(idx.date, index=idx)
    session_id = session_date.where(is_session)

    bars_since_open = pd.Series(np.nan, index=idx)
    session_open = pd.Series(np.nan, index=idx)
    leg_low = pd.Series(np.nan, index=idx)

    sess_rows = is_session
    if sess_rows.any():
        g = df.loc[sess_rows].groupby(session_id[sess_rows])
        # cumcount: posición dentro de la sesión usando solo barras ya vistas -> causal
        bars_since_open.loc[sess_rows] = g.cumcount().values
        # 'first' del open de la sesión: ya ocurrió en o antes de la barra actual -> causal
        session_open.loc[sess_rows] = g["open"].transform("first").values
        # cummin: mínimo acumulado desde el inicio de sesión HASTA la barra actual
        # (nunca usa barras futuras de la sesión) -> corrige el leak de la versión anterior,
        # que usaba el mínimo de TODA la sesión (incluyendo barras aún no cerradas).
        leg_low.loc[sess_rows] = g["low"].cummin().values

    return is_session, bars_since_open, session_open, leg_low


def indicators(df, london_open_hour, leg_hours, ret_mult, hold_bars, lookback_sessions):
    idx = df.index
    is_session, bars_since_open, session_open, leg_low = _session_frame(df, london_open_hour)

    cum_ret = (df["close"] - session_open) / session_open

    # barra en la que se mide el tramo: la que cierra 'leg_hours' horas tras la apertura
    trigger_idx = 2 * leg_hours - 1  # barras de 30min -> 2 por hora, 0-indexado
    is_trigger = is_session & (bars_since_open == trigger_idx)

    leg_ret = cum_ret.where(is_trigger)
    trigger_vals = leg_ret.dropna()
    # mediana de |retorno| del mismo tramo en sesiones PASADAS (shift(1) excluye la sesión actual)
    hist_median = trigger_vals.abs().rolling(lookback_sessions, min_periods=5).median().shift(1)

    hist_median_abs_ret = pd.Series(np.nan, index=idx)
    hist_median_abs_ret.loc[trigger_vals.index] = hist_median.values

    out = pd.DataFrame(index=idx)
    out["is_session"] = is_session
    out["bars_since_open"] = bars_since_open
    out["session_open"] = session_open
    out["cum_ret"] = cum_ret
    out["leg_low"] = leg_low
    out["is_trigger"] = is_trigger
    out["hist_median_abs_ret"] = hist_median_abs_ret
    return out


def generate_signals(df, london_open_hour, leg_hours, ret_mult, hold_bars, lookback_sessions):
    ind = indicators(df, london_open_hour, leg_hours, ret_mult, hold_bars, lookback_sessions)
    n = len(df)

    is_session = ind["is_session"].values
    bars_since_open = ind["bars_since_open"].values
    is_trigger = ind["is_trigger"].values
    cum_ret = ind["cum_ret"].values
    median_abs = ind["hist_median_abs_ret"].values
    leg_low = ind["leg_low"].values
    close = df["close"].values

    bars_per_session = int(SESSION_LENGTH_HOURS * 2)
    last_bar_idx = bars_per_session - 1

    entry_signal = np.zeros(n, dtype=bool)
    for i in range(n):
        if is_trigger[i] and not np.isnan(median_abs[i]):
            if cum_ret[i] > 0 and abs(cum_ret[i]) > ret_mult * median_abs[i]:
                entry_signal[i] = True

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_leg_low = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            # invalidación: el precio retrocede por debajo del mínimo del tramo medido
            if close[i] < entry_leg_low:
                exit_now = True

            # tiempo máximo en posición
            if bars_held >= hold_bars:
                exit_now = True

            # cierre forzoso: última barra de la sesión de Londres (cálculo causal,
            # basado solo en la posición de la barra actual dentro de su propia sesión)
            if is_session[i] and not np.isnan(bars_since_open[i]) and bars_since_open[i] == last_bar_idx:
                exit_now = True

            # salvaguarda: nunca mantener posición fuera de la ventana de sesión
            if not is_session[i]:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                entry_leg_low = np.nan
                continue

        if not in_position and entry_signal[i]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            entry_leg_low = leg_low[i]

    return entries, exits