import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_pos": (0.1, 0.5, "float"),
    "hold_bars": (2, 24, "int"),
    "invalid_buffer": (0.0, 0.03, "float"),
}


def _week_ids(index):
    # Identificador de semana ISO (anio*100 + semana), monotono creciente en el tiempo.
    iso = index.isocalendar()
    wid = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    wid.index = index
    return wid


def _prev_week_levels(df):
    """
    Para cada barra, calcula high/low/close de la SEMANA ANTERIOR ya cerrada
    (nunca de la semana en curso), y marca la primera barra ya cerrada de
    cada semana. Todo causal: la semana anterior esta completa antes de que
    empiece la semana actual.
    """
    wid = _week_ids(df.index)

    tmp = pd.DataFrame(
        {"high": df["high"].values, "low": df["low"].values, "close": df["close"].values, "wid": wid.values},
        index=df.index,
    )
    agg = tmp.groupby("wid").agg(w_high=("high", "max"), w_low=("low", "min"), w_close=("close", "last"))
    agg = agg.sort_index()  # orden cronologico de semanas (wid crece con el tiempo)
    agg_prev = agg.shift(1)  # estadisticas de la semana INMEDIATAMENTE anterior

    prev_high = wid.map(agg_prev["w_high"])
    prev_low = wid.map(agg_prev["w_low"])
    prev_close = wid.map(agg_prev["w_close"])
    is_first_bar_of_week = wid.ne(wid.shift(1))

    return prev_high, prev_low, prev_close, is_first_bar_of_week


def indicators(df, umbral_pos, hold_bars, invalid_buffer):
    prev_high, prev_low, prev_close, is_first_bar_of_week = _prev_week_levels(df)

    rango_semana = prev_high - prev_low
    rango_semana_safe = rango_semana.replace(0, np.nan)
    pos_cierre = (prev_close - prev_low) / rango_semana_safe

    close_gt_open = (df["close"] > df["open"]).astype(float)
    entry_condition = (
        (pos_cierre < umbral_pos) & (df["close"] > df["open"]) & is_first_bar_of_week
    ).astype(float)

    invalidation_level = df["low"] * (1.0 - invalid_buffer)

    out = pd.DataFrame(index=df.index)
    out["prev_week_high"] = prev_high
    out["prev_week_low"] = prev_low
    out["prev_week_close"] = prev_close
    out["rango_semana_prev"] = rango_semana
    out["pos_cierre"] = pos_cierre
    out["is_first_bar_of_week"] = is_first_bar_of_week.astype(float)
    out["close_gt_open"] = close_gt_open
    out["entry_condition"] = entry_condition
    out["invalidation_level"] = invalidation_level
    out["hold_bars_target"] = float(hold_bars)

    return out


def generate_signals(df, umbral_pos, hold_bars, invalid_buffer):
    prev_high, prev_low, prev_close, is_first_bar_of_week = _prev_week_levels(df)

    rango_semana = prev_high - prev_low
    rango_semana_safe = rango_semana.replace(0, np.nan)
    pos_cierre = (prev_close - prev_low) / rango_semana_safe

    entry_raw = (
        (pos_cierre < umbral_pos) & (df["close"] > df["open"]) & is_first_bar_of_week
    ).fillna(False).values

    lows = df["low"].values
    closes = df["close"].values
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    invalid_level = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if closes[i] < invalid_level or bars_since_entry >= hold_bars:
                exits[i] = True
                in_position = False
                continue

        if (not in_position) and entry_raw[i]:
            entries[i] = True
            in_position = True
            bars_since_entry = 0
            invalid_level = lows[i] * (1.0 - invalid_buffer)

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits