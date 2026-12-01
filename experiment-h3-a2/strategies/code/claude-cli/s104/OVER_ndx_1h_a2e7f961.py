import numpy as np
import pandas as pd

# Ventana horaria (UTC) que aproxima la sesión de contado americana del Nasdaq
# (NYSE/Nasdaq cash ~09:30-16:00 ET). Son constantes de diseño del filtro de
# sesión, no parámetros libres de optimización.
SESSION_OPEN_HOUR = 14   # primera barra 1h de la sesión de contado
SESSION_CLOSE_HOUR = 20  # última barra 1h de la sesión de contado (ya cerrada)

PARAM_SPACE = {
    "range_ratio": (0.3, 1.7, "float"),
    "range_n": (5, 60, "int"),
    "trend_n": (5, 100, "int"),
    "max_hold": (4, 48, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, range_ratio, range_n, trend_n, max_hold):
    idx = df.index
    hour = idx.hour

    is_session_close = pd.Series(hour == SESSION_CLOSE_HOUR, index=idx)
    is_session_open = pd.Series(hour == SESSION_OPEN_HOUR, index=idx)

    tr = _true_range(df)

    # id de sesión: fecha calendario de cada barra (causal, no mira futuro)
    session_id = pd.Series(idx.date, index=idx)

    # rango verdadero acumulado dentro de la sesión en curso, solo con barras
    # ya cerradas (cumsum dentro de cada grupo de sesión es causal)
    session_cum_tr = tr.groupby(session_id).cumsum()

    # rango final de cada sesión, tomado únicamente en la barra de cierre
    session_final_range = session_cum_tr.where(is_session_close)
    closes_only = session_final_range.dropna()

    # media del rango final sobre las últimas range_n sesiones PREVIAS
    # (rolling + shift(1) excluye la sesión actual: nada de futuro)
    avg_range_sessions = closes_only.rolling(range_n, min_periods=range_n).mean().shift(1)

    # se propaga hacia adelante (ffill = solo pasado) para tener el valor
    # vigente en cada barra de cierre de sesión
    avg_range_full = avg_range_sessions.reindex(idx).ffill()

    ratio_value = session_cum_tr / avg_range_full

    sma_trend = df["close"].rolling(trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(
        {
            "true_range": tr,
            "session_cum_true_range": session_cum_tr,
            "avg_session_range": avg_range_full,
            "range_ratio_value": ratio_value,
            "sma_trend": sma_trend,
            "is_session_close": is_session_close.astype(float),
            "is_session_open": is_session_open.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, range_ratio, range_n, trend_n, max_hold):
    ind = indicators(df, range_ratio, range_n, trend_n, max_hold)

    is_close = ind["is_session_close"].astype(bool)
    is_open = ind["is_session_open"].astype(bool)

    calm_session = ind["session_cum_true_range"] < (range_ratio * ind["avg_session_range"])
    trend_ok = df["close"] > ind["sma_trend"]

    valid = ind["avg_session_range"].notna() & ind["sma_trend"].notna()

    entries = is_close & calm_session & trend_ok & valid
    entries = entries.fillna(False)

    # barras transcurridas desde la última entrada (vectorizado, solo pasado)
    bar_pos = pd.Series(np.arange(len(df)), index=df.index)
    last_entry_pos = bar_pos.where(entries).ffill()
    bars_since_entry = bar_pos - last_entry_pos
    timeout_exit = bars_since_entry >= max_hold
    timeout_exit = timeout_exit.fillna(False)

    exits = (is_open | timeout_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits