import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_hours": (12, 72, "int"),
    "n_conf": (1, 8, "int"),
    "min_gap_atr": (0.1, 2.0, "float"),
    "atr_window": (5, 40, "int"),
    "hold_bars": (3, 60, "int"),
}


def indicators(df, gap_hours, n_conf, min_gap_atr, atr_window, hold_bars):
    """
    Valores continuos intermedios para la estrategia de continuación del
    hueco de reapertura semanal.

    - atr: rango verdadero medio de atr_window barras (causal).
    - dt_hours: horas transcurridas entre una barra y la anterior en el
      índice temporal (detecta el corte de fin de semana / festivo).
    - gap_event: 1 en la primera barra tras una interrupción > gap_hours.
    - gap_id: identificador de "episodio de reapertura" (incrementa en
      cada gap_event), usado para agrupar las barras posteriores a un hueco.
    - bars_since_gap: nº de barras transcurridas desde el gap_event de su
      episodio (0 en la propia barra de reapertura).
    - running_min_low: mínimo acumulado del low desde el inicio del
      episodio hasta la barra actual (causal, cummin dentro del grupo).
    - c_prev: cierre de la última barra antes del hueco (viernes),
      propagado a todas las barras del episodio.
    - is_bullish: 1 si la primera barra de reapertura cerró por encima
      de c_prev.
    - gap_size: distancia entre el cierre de la primera barra de
      reapertura y c_prev.
    - gap_atr_ratio: gap_size normalizado por el ATR calculado hasta la
      barra previa al hueco (evita mezclar el rango del propio hueco).
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    idx = df.index.to_series()
    dt_hours = idx.diff().dt.total_seconds() / 3600.0

    gap_event = (dt_hours > gap_hours).fillna(False)
    gap_id = gap_event.cumsum()

    grouped = df.groupby(gap_id)
    bars_since_gap = grouped.cumcount()
    running_min_low = grouped["low"].cummin()

    c_prev_raw = prev_close.where(gap_event)
    c_prev = c_prev_raw.groupby(gap_id).transform("first")

    atr_at_gap_raw = atr.shift(1).where(gap_event)
    atr_at_gap = atr_at_gap_raw.groupby(gap_id).transform("first")

    reopen_close_raw = close.where(gap_event)
    is_bullish_raw = (reopen_close_raw > c_prev_raw).where(gap_event)
    is_bullish = is_bullish_raw.groupby(gap_id).transform("first").fillna(False).astype(bool)

    gap_size_raw = reopen_close_raw - c_prev_raw
    gap_size = gap_size_raw.groupby(gap_id).transform("first")

    atr_safe = atr_at_gap.replace(0.0, np.nan)
    gap_atr_ratio = gap_size / atr_safe

    out = pd.DataFrame(
        {
            "atr": atr,
            "dt_hours": dt_hours,
            "gap_event": gap_event.astype(int),
            "gap_id": gap_id,
            "bars_since_gap": bars_since_gap,
            "running_min_low": running_min_low,
            "c_prev": c_prev,
            "is_bullish": is_bullish.astype(int),
            "gap_size": gap_size,
            "gap_atr_ratio": gap_atr_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_hours, n_conf, min_gap_atr, atr_window, hold_bars):
    ind = indicators(df, gap_hours, n_conf, min_gap_atr, atr_window, hold_bars)

    cond_window = ind["bars_since_gap"] == n_conf
    cond_bullish = ind["is_bullish"].astype(bool)
    cond_nofill = ind["running_min_low"] > ind["c_prev"]
    cond_gapsize = ind["gap_atr_ratio"] > min_gap_atr

    entries_raw = (cond_window & cond_bullish & cond_nofill & cond_gapsize).fillna(False)

    n = len(df)
    close_vals = df["close"].values
    c_prev_vals = ind["c_prev"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_positions = np.where(entries_raw.values)[0]

    for pos in entry_positions:
        entries[pos] = True
        anchor = c_prev_vals[pos]
        if not np.isfinite(anchor):
            continue

        last_t = min(pos + hold_bars, n - 1)
        exit_pos = None
        for t in range(pos + 1, last_t + 1):
            if close_vals[t] < anchor:
                exit_pos = t
                break
        if exit_pos is None:
            exit_pos = last_t
        exits[exit_pos] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits