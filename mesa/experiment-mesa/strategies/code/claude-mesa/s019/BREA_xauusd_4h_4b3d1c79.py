import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_days": (2, 8, "int"),
    "hold_bars": (2, 15, "int"),
    "tp_mult": (0.5, 4.0, "float"),
    "sl_mult": (1.0, 5.0, "float"),
}

_VALID_HOURS = (4, 8, 12, 16, 20)
_ENTRY_HOURS = (4, 8, 12, 16)
_SCALE_WINDOW = 60


def _broker_day(index):
    # Jornada de broker: barras de hora 0 a 20 pertenecen al mismo "dia"
    # que arranca en la hora 0. Usamos la fecha normalizada como id de jornada.
    return index.floor("D")


def indicators(df, n_days, hold_bars, tp_mult, sl_mult):
    idx = df.index
    hour = idx.hour

    valid_hour_mask = pd.Series(np.isin(hour, _VALID_HOURS), index=idx)
    entry_hour_mask = pd.Series(np.isin(hour, _ENTRY_HOURS), index=idx)

    day_id = pd.Series(_broker_day(idx), index=idx)

    # high solo de barras validas (4,8,12,16,20); NaN en las demas (ej. hora 0)
    high_valid = df["high"].where(valid_hour_mask)

    # Maximo por jornada de broker, usando solo barras validas de esa jornada.
    daily_max = high_valid.groupby(day_id).max()

    # Mapeamos cada barra a la lista ordenada de jornadas unicas (completas).
    unique_days = pd.Index(day_id.unique())
    # posicion de la jornada de cada barra dentro de la lista de jornadas unicas
    day_pos = pd.Series(day_id.map({d: i for i, d in enumerate(unique_days)}), index=idx)

    # Para cada jornada unica, el nivel = maximo de daily_max de las n_days
    # jornadas completas inmediatamente anteriores.
    daily_max_arr = daily_max.reindex(unique_days).values.astype(float)
    n = len(unique_days)
    level_per_day = np.full(n, np.nan)
    for i in range(n):
        start = i - n_days
        if start < 0:
            continue
        window = daily_max_arr[start:i]
        if np.all(np.isnan(window)):
            continue
        level_per_day[i] = np.nanmax(window)
    level_series_by_day = pd.Series(level_per_day, index=unique_days)

    nivel = day_pos.map(lambda p: level_series_by_day.iloc[int(p)]).astype(float)
    nivel.index = idx

    # escala(t): media de (high-low)/close sobre las ultimas 60 barras
    # validas (horas 4,8,12,16,20) hasta t inclusive.
    range_rel = ((df["high"] - df["low"]) / df["close"]).where(valid_hour_mask)
    range_rel_valid_only = range_rel.dropna()
    escala_valid_only = range_rel_valid_only.rolling(
        window=_SCALE_WINDOW, min_periods=_SCALE_WINDOW
    ).mean()
    escala = escala_valid_only.reindex(idx)
    escala = escala.ffill().where(valid_hour_mask)
    # para barras no validas, dejamos el ultimo valor conocido disponible
    # (no se usara para abrir posicion en esas barras de todos modos)
    escala_full = escala_valid_only.reindex(idx).ffill()

    out = pd.DataFrame(index=idx)
    out["nivel"] = nivel
    out["escala"] = escala_full
    out["valid_hour"] = valid_hour_mask
    out["entry_hour"] = entry_hour_mask
    out["close"] = df["close"]
    return out


def generate_signals(df, n_days, hold_bars, tp_mult, sl_mult):
    ind = indicators(df, n_days, hold_bars, tp_mult, sl_mult)
    idx = df.index
    close = df["close"]

    nivel = ind["nivel"]
    escala = ind["escala"]
    entry_hour_mask = ind["entry_hour"]
    valid_hour_mask = ind["valid_hour"]

    n = len(idx)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.values
    nivel_arr = nivel.values
    escala_arr = escala.values
    entry_hour_arr = entry_hour_mask.values
    valid_hour_arr = valid_hour_mask.values

    # Candidatas a entrada: hora 4/8/12/16, close > nivel, nivel y escala validos
    cond_candidate = (
        entry_hour_arr
        & ~np.isnan(nivel_arr)
        & ~np.isnan(escala_arr)
        & (close_arr > nivel_arr)
    )

    in_position = False
    entry_price = np.nan
    target = np.nan
    stop = np.nan
    valid_bars_since_entry = 0  # conteo en barras validas (4,8,12,16,20)
    i = 0
    while i < n:
        if not in_position:
            if cond_candidate[i]:
                in_position = True
                entry_price = close_arr[i]
                esc = escala_arr[i]
                target = entry_price * (1.0 + tp_mult * esc)
                stop = entry_price * (1.0 - sl_mult * esc)
                entries[i] = True
                valid_bars_since_entry = 0
        else:
            if valid_hour_arr[i]:
                valid_bars_since_entry += 1

            if entry_hour_arr[i]:
                c = close_arr[i]
                hit_stop = c <= stop
                hit_target = c >= target
                hit_tp_sl = hit_stop or hit_target
                hit_hold = valid_bars_since_entry >= hold_bars

                if hit_tp_sl or hit_hold:
                    exits[i] = True
                    in_position = False
                    entry_price = np.nan
                    target = np.nan
                    stop = np.nan
                    valid_bars_since_entry = 0
        i += 1

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s