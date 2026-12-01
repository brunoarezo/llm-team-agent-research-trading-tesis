import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (18, 22, "int"),
    "hora_apertura": (11, 15, "int"),
    "rango_max": (0.6, 1.6, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (10, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_cierre, hora_apertura, rango_max, atr_n, hold_max):
    idx = df.index
    hour = idx.hour

    is_close_bar = (hour == hora_cierre).astype(int)
    is_open_bar = (hour == hora_apertura).astype(int)

    tr = _true_range(df)

    # Rango verdadero de la sesión que termina en cada barra de cierre:
    # suma de TR desde la barra siguiente a la última barra de cierre
    # hasta la barra actual. Se calcula de forma causal con un contador
    # que se reinicia en cada barra de cierre.
    session_id = is_close_bar.cumsum()
    # TR acumulado por sesión, solo usando datos hasta la barra actual
    session_tr_cum = tr.groupby(session_id).cumsum()

    # Rango de la sesión ya cerrada, valor fijado en cada barra de cierre
    session_range_at_close = session_tr_cum.where(is_close_bar.astype(bool))
    session_range_at_close = session_range_at_close.ffill()

    # Media móvil (causal) del rango de sesión sobre las últimas atr_n
    # sesiones cerradas, tomando solo los valores registrados en barras
    # de cierre previas (shift(1) para no incluir la sesión actual).
    range_series_only_close = session_range_at_close.where(is_close_bar.astype(bool))
    range_at_close_prev = range_series_only_close.shift(1).ffill()
    avg_range = range_at_close_prev.rolling(window=atr_n, min_periods=atr_n).mean()

    range_ratio = session_range_at_close / avg_range

    out = pd.DataFrame(index=idx)
    out["true_range"] = tr
    out["is_close_bar"] = is_close_bar
    out["is_open_bar"] = is_open_bar
    out["session_range_at_close"] = session_range_at_close
    out["avg_range_prev_sessions"] = avg_range
    out["range_ratio"] = range_ratio
    return out


def generate_signals(df, hora_cierre, hora_apertura, rango_max, atr_n, hold_max):
    ind = indicators(df, hora_cierre, hora_apertura, rango_max, atr_n, hold_max)
    idx = df.index
    n = len(idx)

    is_close_bar = ind["is_close_bar"].astype(bool).to_numpy()
    is_open_bar = ind["is_open_bar"].astype(bool).to_numpy()
    range_ratio = ind["range_ratio"].to_numpy()

    entry_cond = is_close_bar & (range_ratio < rango_max) & ~np.isnan(range_ratio)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if is_open_bar[i]:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
            elif bars_since_entry >= hold_max:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
            else:
                continue

        if not in_position and entry_cond[i]:
            entries[i] = True
            in_position = True
            bars_since_entry = 0

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s