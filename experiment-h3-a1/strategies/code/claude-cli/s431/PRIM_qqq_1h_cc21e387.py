import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_lb": (40, 350, "int"),
    "act_pct_max": (50, 90, "float"),
    "act_lookback": (60, 180, "int"),
}


def _session_id(index):
    # Agrupa barras por día de sesión regular usando la fecha del índice.
    return index.normalize()


def indicators(df, trend_lb, act_pct_max, act_lookback):
    close = df["close"]
    volume = df["volume"]

    sma_trend = close.rolling(window=trend_lb, min_periods=trend_lb).mean()

    sessions = _session_id(df.index)
    sess_vol_cum = volume.groupby(sessions).cumsum()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["session_id"] = sessions
    out["sess_vol_cum"] = sess_vol_cum
    out["bar_vol"] = volume
    return out


def generate_signals(df, trend_lb, act_pct_max, act_lookback):
    close = df["close"]
    volume = df["volume"]
    idx = df.index

    sma_trend = close.rolling(window=trend_lb, min_periods=trend_lb).mean()
    regime_up = close > sma_trend

    sessions = _session_id(idx)
    session_vals, session_inv = np.unique(sessions.values, return_inverse=True)
    n_sessions = len(session_vals)

    # Para cada barra, posición dentro de la sesión (0 = primera barra) y
    # total de barras en esa sesión.
    sess_bar_count = pd.Series(1, index=idx).groupby(sessions).transform("size")
    sess_bar_pos = pd.Series(range(len(idx)), index=idx).groupby(sessions).rank(method="first") - 1

    # Volumen de tics acumulado dentro de cada sesión, barra a barra.
    sess_vol_cum = volume.groupby(sessions).cumsum()

    # Volumen TOTAL de cada sesión completa (suma final de esa sesión), para
    # construir la distribución histórica de actividad por sesión. Esto es
    # información que solo se conoce al cierre de la sesión; para evaluar
    # "día tranquilo" en tiempo real usamos el acumulado parcial comparado
    # contra la distribución de totales de sesiones PASADAS (ya cerradas).
    session_total_vol = volume.groupby(sessions).transform("sum")
    # Serie de un valor por sesión (total final de esa sesión), ordenada
    # cronológicamente por orden de aparición de la sesión.
    per_session_total = pd.Series(session_total_vol.values, index=sessions.values)
    per_session_total = per_session_total.groupby(level=0).first()
    per_session_total = per_session_total.reindex(pd.unique(sessions.values))

    # Percentil del acumulado parcial de la sesión actual frente a los
    # totales de las `act_lookback` sesiones anteriores ya cerradas (sin
    # incluir la sesión en curso, que aún no cerró).
    lookback_pct = per_session_total.rolling(
        window=act_lookback, min_periods=max(5, act_lookback // 3)
    ).quantile(act_pct_max / 100.0)
    # Se desplaza una posición para que al evaluar la sesión actual se use
    # solo la ventana de sesiones previas ya cerradas (no futura).
    lookback_pct_prev = lookback_pct.shift(1)

    threshold_per_bar = sessions.map(
        lambda s: lookback_pct_prev.get(s, np.nan)
    )
    threshold_per_bar = pd.Series(threshold_per_bar.values, index=idx)

    quiet_day = sess_vol_cum <= threshold_per_bar

    # Penúltima barra completa de la sesión: posición == count - 2
    is_second_to_last = sess_bar_pos == (sess_bar_count - 2)
    # Primera barra completa de la sesión siguiente: posición == 0
    is_first_of_session = sess_bar_pos == 0

    entries_raw = regime_up & quiet_day & is_second_to_last
    entries_raw = entries_raw.fillna(False)

    exits_raw = is_first_of_session
    exits_raw = exits_raw.fillna(False)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    in_position = False
    for i in range(len(idx)):
        if not in_position and entries_raw.iloc[i]:
            entries.iloc[i] = True
            in_position = True
        elif in_position and exits_raw.iloc[i]:
            exits.iloc[i] = True
            in_position = False

    return entries, exits