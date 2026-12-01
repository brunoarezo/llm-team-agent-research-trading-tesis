import pandas as pd
import numpy as np

PARAM_SPACE = {
    "asia_start": (0, 4, "int"),
    "asia_end": (5, 9, "int"),
    "entry_frac": (0.1, 0.9, "float"),
    "range_mult": (0.8, 2.5, "float"),
    "lookback_days": (5, 30, "int"),
}


def _session_levels(df, asia_start, asia_end):
    """Calcula, para cada barra, el máximo/mínimo/amplitud del rango asiático
    de la sesión (día calendario) a la que pertenece esa barra, usando SOLO
    barras ya cerradas dentro de la ventana [asia_start, asia_end) horas.
    Los valores se calculan por día y se propagan hacia adelante dentro del
    mismo día natural (no se usan valores del futuro respecto a la barra)."""
    hours = df.index.hour
    day = df.index.normalize()

    in_asia = (hours >= asia_start) & (hours < asia_end)

    asia_high = df["high"].where(in_asia)
    asia_low = df["low"].where(in_asia)

    # acumulado expandido dentro del día (solo ve barras pasadas del mismo día)
    grp = pd.Series(day, index=df.index)
    asia_high_cummax = asia_high.groupby(grp).cummax()
    asia_low_cummin = asia_low.groupby(grp).cummin()

    # forward-fill dentro de cada día para que las barras posteriores a
    # asia_end mantengan el último valor conocido del rango asiático
    asia_high_ff = asia_high_cummax.groupby(grp).ffill()
    asia_low_ff = asia_low_cummin.groupby(grp).ffill()

    asia_range = asia_high_ff - asia_low_ff
    asia_mid = (asia_high_ff + asia_low_ff) / 2.0

    return asia_high_ff, asia_low_ff, asia_mid, asia_range, day


def indicators(df, asia_start, asia_end, entry_frac, range_mult, lookback_days):
    asia_high, asia_low, asia_mid, asia_range, day = _session_levels(
        df, asia_start, asia_end
    )

    # amplitud asiática "final" del día (el último valor observado antes de
    # asia_end en ese propio día); se usa para construir la media histórica
    # de amplitudes de días anteriores, sin mirar el día actual todavía en
    # formación más allá de lo ya cerrado.
    daily_asia_range = asia_range.groupby(day).last()
    # media de las amplitudes de los últimos lookback_days días *anteriores*
    # (shift(1) evita incluir el propio día en su media de referencia)
    avg_asia_range_daily = (
        daily_asia_range.shift(1).rolling(lookback_days, min_periods=1).mean()
    )
    avg_asia_range = day.map(avg_asia_range_daily)
    avg_asia_range = pd.Series(avg_asia_range, index=df.index)

    dist_from_mid = df["close"] - asia_mid
    dist_frac = dist_from_mid / asia_range.replace(0, np.nan)

    hours = df.index.hour
    is_first_bar_after_asia = (hours == asia_end)
    is_close_bar = (hours == 16)

    out = pd.DataFrame(index=df.index)
    out["asia_high"] = asia_high
    out["asia_low"] = asia_low
    out["asia_mid"] = asia_mid
    out["asia_range"] = asia_range
    out["avg_asia_range"] = avg_asia_range
    out["dist_frac"] = dist_frac
    out["is_first_bar_after_asia"] = is_first_bar_after_asia.astype(float)
    out["is_close_bar"] = is_close_bar.astype(float)

    return out


def generate_signals(df, asia_start, asia_end, entry_frac, range_mult, lookback_days):
    ind = indicators(df, asia_start, asia_end, entry_frac, range_mult, lookback_days)

    range_ok = ind["asia_range"] < (range_mult * ind["avg_asia_range"])
    below_mid = ind["dist_frac"] < -entry_frac
    is_entry_bar = ind["is_first_bar_after_asia"].astype(bool)

    entries = is_entry_bar & below_mid & range_ok & ind["avg_asia_range"].notna()
    entries = entries.fillna(False)

    # salida por tope temporal (max_hold barras) o cierre a las 16:00
    max_hold = 9  # equivalente a cubrir hasta la barra de las 16:00 desde las 07:00 (ajustable vía asia_end)

    n = len(df)
    entries_arr = entries.to_numpy()
    mid_arr = ind["asia_mid"].to_numpy()
    close_arr = df["close"].to_numpy()
    is_close_bar_arr = ind["is_close_bar"].to_numpy().astype(bool)

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_mid = np.nan

    for i in range(n):
        if in_position:
            hold_bars = i - entry_idx
            touched_mid = (
                not np.isnan(entry_mid)
                and not np.isnan(close_arr[i])
                and (
                    (close_arr[i] >= entry_mid)
                )
            )
            time_stop = hold_bars >= max_hold
            session_close = is_close_bar_arr[i]

            if touched_mid or time_stop or session_close:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_mid = np.nan
            continue

        if entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_mid = mid_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits