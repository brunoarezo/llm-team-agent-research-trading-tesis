import pandas as pd

PARAM_SPACE = {
    "gap_min_pct": (0.05, 1.5, "float"),
    "rango_max_atr": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (5, 200, "int"),
    "stop_pct": (0.5, 5.0, "float"),
}


def indicators(df, gap_min_pct, rango_max_atr, atr_n, hold_max, stop_pct):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    # True range / ATR causal (usa solo la barra actual y pasado)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=int(atr_n), min_periods=int(atr_n)).mean()
    atr_prev = atr.shift(1)

    # Salto temporal entre barras consecutivas del índice (detecta el cierre de fin de semana)
    hours_gap = pd.Series(df.index, index=df.index).diff().dt.total_seconds() / 3600.0
    is_reopen = hours_gap >= 20.0

    gap_pct = (open_ - prev_close) / prev_close * 100.0
    bar_range = high - low
    range_ratio = bar_range / atr_prev

    out = pd.DataFrame(index=df.index)
    out["hours_gap"] = hours_gap
    out["is_reopen"] = is_reopen.astype(float)
    out["prev_close"] = prev_close
    out["gap_pct"] = gap_pct
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    return out


def generate_signals(df, gap_min_pct, rango_max_atr, atr_n, hold_max, stop_pct):
    ind = indicators(df, gap_min_pct, rango_max_atr, atr_n, hold_max, stop_pct)

    is_reopen = ind["is_reopen"] > 0.5
    gap_pct = ind["gap_pct"]
    range_ratio = ind["range_ratio"]

    # Entrada: barra de reapertura semanal con hueco bajista significativo
    # y sin rango anormalmente amplio (evita huecos por noticia extrema)
    entry_condition = (
        is_reopen
        & (gap_pct < -float(gap_min_pct))
        & (range_ratio <= float(rango_max_atr))
    )
    entries = entry_condition.fillna(False)

    close = df["close"]
    open_ = df["open"]

    # Referencias de la operación abierta, propagadas desde la última entrada
    prev_close_at_entry = ind["prev_close"].where(entries).ffill()
    open_at_entry = open_.where(entries).ffill()

    entry_group = entries.cumsum()
    bars_since_entry = entries.groupby(entry_group).cumcount()
    has_reference = entry_group > 0

    exit_fill = close >= prev_close_at_entry
    exit_hold = bars_since_entry >= int(hold_max)
    exit_stop = close < (open_at_entry * (1.0 - float(stop_pct) / 100.0))

    # No se evalúa la salida en la propia barra de entrada (bars_since_entry >= 1)
    exit_condition = (exit_fill | exit_hold | exit_stop) & has_reference & (bars_since_entry >= 1)
    exits = exit_condition.fillna(False)

    return entries, exits