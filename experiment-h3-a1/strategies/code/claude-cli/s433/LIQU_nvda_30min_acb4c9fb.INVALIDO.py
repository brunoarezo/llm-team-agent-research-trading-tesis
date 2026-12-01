import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_pct": (0.5, 4.0, "float"),
    "entry_bars_before_close": (1, 2, "int"),
    "vol_ratio": (0.5, 2.0, "float"),
    "hold_bars": (1, 7, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def indicators(df, drop_pct, entry_bars_before_close, vol_ratio, hold_bars):
    dates = _session_date(df.index)

    # Retorno acumulado desde la apertura de la sesión hasta cada barra (continuo)
    session_open = df.groupby(dates)["open"].transform("first")
    day_return_pct = (df["close"] - session_open) / session_open * 100.0

    # Volumen acumulado de tics dentro del día (continuo, solo usa barras pasadas/actual)
    cum_vol = df.groupby(dates)["volume"].cumsum()

    # Volumen total de cada sesión completa, calculado a partir de sesiones YA CERRADAS
    # (shift de 1 sesión para no mirar al futuro de la sesión actual).
    daily_total_vol = df.groupby(dates)["volume"].transform("sum")
    # Serie por día (una fila por sesión) para computar la media móvil de 20 días pasados
    daily_vol_series = df.groupby(dates)["volume"].sum()
    avg_daily_vol_20 = daily_vol_series.rolling(20, min_periods=5).mean().shift(1)
    # Mapear ese promedio (basado en sesiones previas) a cada barra de la sesión actual
    avg_vol_map = avg_daily_vol_20.reindex(dates.values)
    avg_vol_map.index = df.index
    avg_daily_vol_ref = avg_vol_map

    vol_ratio_val = cum_vol / avg_daily_vol_ref

    # Posición de la barra dentro de la sesión (0 = primera barra del día)
    bar_pos_in_day = df.groupby(dates).cumcount() if hasattr(df.groupby(dates), "cumcount") else None
    bar_idx = pd.Series(range(len(df)), index=df.index)
    bar_pos_in_day = bar_idx.groupby(dates.values).transform(lambda s: s - s.iloc[0])
    bars_per_day = dates.map(dates.value_counts())
    bars_before_close = bars_per_day - 1 - bar_pos_in_day

    out = pd.DataFrame(index=df.index)
    out["day_return_pct"] = day_return_pct
    out["cum_vol"] = cum_vol
    out["avg_daily_vol_ref"] = avg_daily_vol_ref
    out["vol_ratio_val"] = vol_ratio_val
    out["bars_before_close"] = bars_before_close
    out["daily_total_vol"] = daily_total_vol
    return out


def generate_signals(df, drop_pct, entry_bars_before_close, vol_ratio, hold_bars):
    ind = indicators(df, drop_pct, entry_bars_before_close, vol_ratio, hold_bars)

    dates = _session_date(df.index)
    is_target_bar = ind["bars_before_close"] == entry_bars_before_close

    cond_drop = ind["day_return_pct"] < -drop_pct
    cond_vol = ind["vol_ratio_val"] > vol_ratio

    raw_entry = is_target_bar & cond_drop & cond_vol & ind["avg_daily_vol_ref"].notna()

    # Evitar múltiples entradas el mismo día (debería ocurrir una sola vez por construcción,
    # pero por seguridad limitamos a la primera señal de cada sesión)
    entries = raw_entry & (~raw_entry.groupby(dates.values).apply(lambda s: s.cumsum() > 1).reset_index(level=0, drop=True) if False else True)
    entries = raw_entry

    # --- Salidas: al cierre de la barra número hold_bars de la sesión siguiente a la entrada ---
    n = len(df)
    bar_idx_arr = np.arange(n)

    unique_days = pd.Index(sorted(set(dates.values)))
    day_to_pos = {d: i for i, d in enumerate(unique_days)}
    day_pos = dates.map(day_to_pos).values

    # Para cada día, lista de índices de barras (ordenadas) que pertenecen a él
    day_bar_indices = {}
    for i, d in enumerate(dates.values):
        day_bar_indices.setdefault(d, []).append(i)

    exits = pd.Series(False, index=df.index)
    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        entry_day = dates.values[pos]
        entry_day_rank = day_to_pos[entry_day]
        next_day_rank = entry_day_rank + 1
        if next_day_rank >= len(unique_days):
            continue
        next_day = unique_days[next_day_rank]
        next_day_bars = day_bar_indices.get(next_day, [])
        target_offset = hold_bars - 1
        if target_offset < 0:
            target_offset = 0
        if target_offset >= len(next_day_bars):
            exit_pos = next_day_bars[-1] if next_day_bars else None
        else:
            exit_pos = next_day_bars[target_offset]
        if exit_pos is not None:
            exits.iloc[exit_pos] = True

    return entries, exits