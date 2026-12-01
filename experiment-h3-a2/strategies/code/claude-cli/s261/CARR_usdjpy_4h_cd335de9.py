import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rollover_hour": (0, 23, "int"),
    "trend_n": (5, 60, "int"),
    "hold_bars": (1, 18, "int"),
    "stop_n": (2, 40, "int"),
}


def _rollover_mask(df, rollover_hour):
    """Marca las barras cuya hora de apertura es la más cercana a rollover_hour
    entre las horas realmente presentes en el índice (evita que el filtro de
    hora quede vacío cuando rollover_hour no coincide exactamente con el
    calendario de barras de 4h del proveedor de datos)."""
    hours = df.index.hour.values
    unique_hours = np.unique(hours)
    target = rollover_hour % 24
    diffs = np.abs(unique_hours - target)
    diffs = np.minimum(diffs, 24 - diffs)
    target_hour = unique_hours[np.argmin(diffs)]
    return hours == target_hour


def indicators(df, rollover_hour, trend_n, hold_bars, stop_n):
    close = df["close"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    # Media y referencia evaluadas con barras ya cerradas antes de la barra actual.
    sma_prev = sma_trend.shift(1)
    sma_prev_ref = sma_trend.shift(1 + trend_n)
    prev_close = close.shift(1)

    rolling_min = close.rolling(stop_n, min_periods=stop_n).min()
    stop_level_at_entry = rolling_min.shift(1)

    is_rollover_bar = pd.Series(
        _rollover_mask(df, rollover_hour).astype(float), index=df.index
    )

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "sma_prev": sma_prev,
            "sma_prev_ref": sma_prev_ref,
            "sma_slope": sma_prev - sma_prev_ref,
            "prev_close": prev_close,
            "rolling_min_stop": rolling_min,
            "stop_level_at_entry": stop_level_at_entry,
            "is_rollover_bar": is_rollover_bar,
        },
        index=df.index,
    )
    # hold_bars no altera ningún cálculo continuo (solo la lógica de salida
    # temporal), se expone igualmente para trazabilidad del parámetro.
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, rollover_hour, trend_n, hold_bars, stop_n):
    ind = indicators(df, rollover_hour, trend_n, hold_bars, stop_n)

    n = len(df)
    close = df["close"].values

    cond1 = (ind["prev_close"] > ind["sma_prev"]).fillna(False)
    cond2 = (ind["sma_prev"] > ind["sma_prev_ref"]).fillna(False)
    is_rollover = ind["is_rollover_bar"].astype(bool)

    raw_entry = (is_rollover & cond1 & cond2).values
    stop_arr = ind["stop_level_at_entry"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    stop_lvl = np.nan

    hold_bars_i = int(hold_bars)

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_i
            breach = (not np.isnan(stop_lvl)) and (close[i] < stop_lvl)
            timed_out = bars_since_entry >= hold_bars_i
            if breach or timed_out:
                exits[i] = True
                in_position = False
                entry_i = -1
                stop_lvl = np.nan
            continue

        if raw_entry[i] and not np.isnan(stop_arr[i]):
            entries[i] = True
            in_position = True
            entry_i = i
            stop_lvl = stop_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits