import pandas as pd
import numpy as np

PARAM_SPACE = {
    "g_min": (0.001, 0.02, "float"),        # hueco bajista minimo exigido (fraccion, ej. 0.001-0.02)
    "g_max_atr": (0.5, 4.0, "float"),       # hueco maximo admitido, en multiplos de ATR diario (excluye huecos de choque)
    "atr_period": (5, 30, "int"),           # dias usados para el ATR diario (filtra el hueco Y define el stop)
    "fill_frac": (0.2, 0.9, "float"),       # fraccion del hueco que debe recuperarse para la salida anticipada
    "stop_atr_mult": (0.5, 3.0, "float"),   # stop de proteccion, en multiplos de ATR diario
}

SESSION_EXIT_HOUR = 15.0  # hora local (media sesion) a la que se cierra la posicion


def _daily_atr_available(df, atr_period):
    """ATR diario (Wilder simple) calculado con dias YA CERRADOS.

    Se desplaza un dia completo (shift(1) sobre la serie diaria) para que,
    al alinearlo con las barras intradia de un dia D, solo use informacion
    de dias estrictamente anteriores a D (nunca el dia en curso).
    """
    daily = df[["high", "low", "close"]].resample("D").agg(
        {"high": "max", "low": "min", "close": "last"}
    )
    daily = daily.dropna(subset=["close"])
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    period = int(atr_period)
    atr = tr.rolling(period, min_periods=period).mean()
    return atr.shift(1)  # disponible al abrir el dia siguiente


def _common(df, atr_period):
    idx = df.index
    dates = pd.Series(idx.normalize(), index=idx)

    first_bar = dates.ne(dates.shift(1))
    if len(first_bar) > 0:
        first_bar.iloc[0] = True

    times = idx.to_series().dt.hour + idx.to_series().dt.minute / 60.0

    prev_close = df["close"].shift(1)
    gap = df["open"] / prev_close - 1.0
    gap_points = df["open"] - prev_close

    atr_daily_available = _daily_atr_available(df, atr_period)
    atr_aligned = dates.map(atr_daily_available)

    return dates, first_bar, times, prev_close, gap, gap_points, atr_aligned


def indicators(df, g_min, g_max_atr, atr_period, fill_frac, stop_atr_mult):
    dates, first_bar, times, prev_close, gap, gap_points, atr_aligned = _common(
        df, atr_period
    )

    gap_atr_units = gap_points.abs() / atr_aligned

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap.where(first_bar)
    out["gap_points"] = gap_points.where(first_bar)
    out["atr_daily"] = atr_aligned
    out["gap_atr_units"] = gap_atr_units.where(first_bar)
    out["first_bar"] = first_bar.astype(float)
    out["time_of_day"] = times
    return out


def generate_signals(df, g_min, g_max_atr, atr_period, fill_frac, stop_atr_mult):
    idx = df.index
    n = len(df)
    dates, first_bar, times, prev_close, gap, gap_points, atr_aligned = _common(
        df, atr_period
    )

    close = df["close"]
    low = df["low"]

    raw_entry = (
        first_bar
        & (gap < -g_min)
        & (gap_points.abs() < g_max_atr * atr_aligned)
        & (close > low)
        & atr_aligned.notna()
        & prev_close.notna()
    )

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    close_vals = close.values
    time_vals = times.values
    raw_entry_vals = raw_entry.values
    first_bar_vals = first_bar.values
    gap_points_vals = gap_points.values
    atr_vals = atr_aligned.values

    in_position = False
    target_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if first_bar_vals[i] and in_position and i > 0:
            # nueva sesion sin haber cerrado antes: se fuerza el cierre en la
            # ultima barra ya observada de la sesion anterior.
            exits.iloc[i - 1] = True
            in_position = False

        if not in_position:
            if raw_entry_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                gap_recovery = fill_frac * abs(gap_points_vals[i])
                target_price = entry_price + gap_recovery
                stop_price = entry_price - stop_atr_mult * atr_vals[i]
                entries.iloc[i] = True
        else:
            hit_time_cutoff = time_vals[i] >= SESSION_EXIT_HOUR
            hit_target = close_vals[i] >= target_price
            hit_stop = close_vals[i] <= stop_price
            if hit_time_cutoff or hit_target or hit_stop:
                exits.iloc[i] = True
                in_position = False

    if in_position and n > 0:
        exits.iloc[n - 1] = True

    return entries, exits