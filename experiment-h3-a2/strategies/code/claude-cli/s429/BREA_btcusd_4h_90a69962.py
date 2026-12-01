import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "buffer_bps": (0.0, 50.0, "float"),
    "ma_len": (30, 300, "int"),
    "atr_mult": (1.0, 4.0, "float"),
    "hold_bars": (12, 126, "int"),
}


def _prior_week_levels(df):
    # Semana calendario ISO. Para cada barra, el máximo/mínimo de la última
    # semana calendario COMPLETA ya cerrada (nunca incluye la semana en curso).
    iso = df.index.isocalendar()
    week_key = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    week_key = pd.Series(week_key.values, index=df.index)

    # Máximo/mínimo por semana calendario, calculado solo con barras pasadas
    # (groupby + cummax/cummin), para luego desplazar por grupo.
    grp = week_key.groupby(week_key)
    running_high = df["high"].groupby(week_key).cummax()
    running_low = df["low"].groupby(week_key).cummin()

    # El máximo/mínimo FINAL de cada semana es el último valor de la cummax/cummin
    # dentro de esa semana. Lo obtenemos y lo asignamos a la semana SIGUIENTE.
    last_high_per_week = running_high.groupby(week_key).transform("last")
    last_low_per_week = running_low.groupby(week_key).transform("last")

    # Para asignar el nivel de la semana anterior a cada barra, usamos el
    # cambio de semana: cuando week_key cambia, el "último nivel" previo es el
    # last_high_per_week de la semana anterior. Construimos una serie por
    # semana -> nivel, y la desplazamos una posición en el índice de semanas
    # únicas ordenadas, luego la mapeamos de vuelta a cada barra por su semana.
    unique_weeks = week_key.drop_duplicates().sort_values()
    week_to_high = last_high_per_week.groupby(week_key).first().reindex(unique_weeks)
    week_to_low = last_low_per_week.groupby(week_key).first().reindex(unique_weeks)

    prev_week_high_map = week_to_high.shift(1)
    prev_week_low_map = week_to_low.shift(1)

    prev_wk_high = week_key.map(prev_week_high_map)
    prev_wk_low = week_key.map(prev_week_low_map)

    prev_wk_high.index = df.index
    prev_wk_low.index = df.index

    return prev_wk_high, prev_wk_low


def indicators(df, buffer_bps, ma_len, atr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_wk_high, prev_wk_low = _prior_week_levels(df)

    ma = close.rolling(window=int(ma_len), min_periods=int(ma_len)).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    breakout_level = prev_wk_high * (1.0 + buffer_bps / 10000.0)

    out = pd.DataFrame(index=df.index)
    out["prev_wk_high"] = prev_wk_high
    out["prev_wk_low"] = prev_wk_low
    out["breakout_level"] = breakout_level
    out["ma"] = ma
    out["atr"] = atr
    return out


def generate_signals(df, buffer_bps, ma_len, atr_mult, hold_bars):
    close = df["close"]
    ind = indicators(df, buffer_bps, ma_len, atr_mult, hold_bars)

    prev_wk_high = ind["prev_wk_high"]
    prev_wk_low = ind["prev_wk_low"]
    breakout_level = ind["breakout_level"]
    ma = ind["ma"]
    atr = ind["atr"]

    valid = prev_wk_high.notna() & prev_wk_low.notna() & ma.notna() & atr.notna()

    raw_entry = (close > breakout_level) & (close > ma) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    running_max_close = -np.inf

    close_vals = close.values
    raw_entry_vals = raw_entry.values
    prev_wk_low_vals = prev_wk_low.values
    atr_vals = atr.values

    hold_bars_int = int(hold_bars)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                running_max_close = close_vals[i]
        else:
            running_max_close = max(running_max_close, close_vals[i])
            trail_stop = running_max_close - atr_mult * atr_vals[i]

            invalidated = (not np.isnan(prev_wk_low_vals[i])) and (close_vals[i] < prev_wk_low_vals[i])
            trailing_hit = (not np.isnan(trail_stop)) and (close_vals[i] < trail_stop)
            time_hit = (i - entry_idx) >= hold_bars_int

            if invalidated or trailing_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                running_max_close = -np.inf

    return entries, exits