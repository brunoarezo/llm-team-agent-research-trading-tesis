import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_days": (2, 10, "int"),
    "hold_bars": (3, 14, "int"),
    "tp_mult": (0.8, 5.0, "float"),
    "sl_mult": (1.0, 5.0, "float"),
}


def _valid_hour_mask(df):
    return df.index.hour.isin([4, 8, 12, 16, 20])


def _entry_hour_mask(df):
    return df.index.hour.isin([4, 8, 12, 16])


def indicators(df, n_days, hold_bars, tp_mult, sl_mult):
    idx = df.index
    valid = _valid_hour_mask(df)

    # "jornada de broker": día calendario de la barra (asumiendo que las horas
    # de broker 4,8,12,16,20 pertenecen todas al mismo día calendario).
    day = pd.Series(idx.date, index=idx)

    high_valid = df["high"].where(valid)
    low_valid = df["low"].where(valid)
    close_valid = df["close"].where(valid)

    # Máximo de high por jornada, solo con barras válidas (horas 4,8,12,16,20).
    daily_max = high_valid.groupby(day).max()

    # Para cada barra t, nivel(t) = max de los daily_max de las n_days
    # jornadas completas inmediatamente anteriores a la jornada de t.
    unique_days = daily_max.index.to_numpy()
    # rolling max de n_days sobre los máximos diarios, desplazado 1 día
    # (para excluir la jornada actual).
    daily_max_series = pd.Series(daily_max.values, index=pd.Index(unique_days, name="day"))
    rolled = daily_max_series.rolling(window=n_days, min_periods=n_days).max()
    level_by_day = rolled.shift(1)  # nivel aplicable a la jornada siguiente

    level_by_day_map = level_by_day.to_dict()
    level = day.map(level_by_day_map)
    level = pd.Series(level.values, index=idx, dtype=float)

    # escala(t) = media de (high-low)/close sobre las últimas 60 barras
    # válidas (horas 4,8,12,16,20) hasta la barra t inclusive.
    range_pct = ((df["high"] - df["low"]) / df["close"]).where(valid)
    range_pct_valid_only = range_pct[valid]
    escala_valid = range_pct_valid_only.rolling(window=60, min_periods=60).mean()
    escala = escala_valid.reindex(idx)
    escala = escala.ffill()
    escala = escala.where(valid)

    out = pd.DataFrame(index=idx)
    out["level"] = level
    out["escala"] = escala
    out["close"] = df["close"]
    out["valid_hour"] = valid
    out["entry_hour"] = _entry_hour_mask(df)
    return out


def generate_signals(df, n_days, hold_bars, tp_mult, sl_mult):
    ind = indicators(df, n_days, hold_bars, tp_mult, sl_mult)
    idx = df.index
    n = len(idx)

    close = df["close"].to_numpy()
    level_arr = ind["level"].to_numpy()
    escala_arr = ind["escala"].to_numpy()
    entry_hour_arr = ind["entry_hour"].to_numpy()
    valid_hour_arr = ind["valid_hour"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_pos = -1
    target = np.nan
    stop = np.nan
    guarded_level = np.nan
    bars_count_since_entry = 0

    for t in range(n):
        if in_position:
            if valid_hour_arr[t]:
                bars_count_since_entry += 1

            if entry_hour_arr[t]:
                c = close[t]
                hit_tp = c >= target
                hit_sl = c <= stop
                hit_level_loss = c < guarded_level
                hit_hold = bars_count_since_entry >= hold_bars

                if hit_tp or hit_sl or hit_level_loss or hit_hold:
                    exits[t] = True
                    in_position = False
                    entry_pos = -1
            continue

        if not in_position and entry_hour_arr[t]:
            lvl = level_arr[t]
            esc = escala_arr[t]
            c = close[t]
            if not np.isnan(lvl) and not np.isnan(esc) and c > lvl:
                entries[t] = True
                in_position = True
                entry_pos = t
                guarded_level = lvl
                target = c * (1 + tp_mult * esc)
                stop = c * (1 - sl_mult * esc)
                bars_count_since_entry = 0

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s