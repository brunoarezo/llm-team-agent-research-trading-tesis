import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),          # d dias usados para el ATR diario
    "gap_min": (0.2, 3.0, "float"),        # g: hueco bajista minimo (en unidades de ATR) para entrar
    "gap_extreme_mult": (1.5, 6.0, "float"),  # gap_max = gap_min * este multiplicador (siempre > gap_min)
    "reversal_frac": (0.05, 0.6, "float"), # fraccion minima de recuperacion dentro de la 1a barra
    "stop_atr_mult": (0.2, 3.0, "float"),  # s: stop en ATR por debajo del minimo de la 1a barra
}


def _session_flags(df):
    """Marca la primera y la ultima barra de cada sesion diaria usando solo
    la estructura de calendario del indice (no precios), sin mirar hacia
    barras de precio futuras."""
    day = pd.Series(df.index.normalize(), index=df.index)
    is_first_bar = day != day.shift(1)
    if len(is_first_bar) > 0:
        is_first_bar.iloc[0] = True
    last_ts_per_day = day.groupby(day.values).transform("max")
    is_last_bar = pd.Series(df.index, index=df.index) == last_ts_per_day
    return day, is_first_bar, is_last_bar


def _daily_atr_and_prevclose(df, day, atr_period):
    """ATR diario y cierre de la sesion anterior, ambos conocidos ANTES de
    la apertura de la sesion de hoy (desplazados un dia)."""
    daily_close = df["close"].groupby(day.values).last()
    daily_high = df["high"].groupby(day.values).max()
    daily_low = df["low"].groupby(day.values).min()

    prev_close_daily = daily_close.shift(1)
    tr = pd.concat([
        daily_high - daily_low,
        (daily_high - prev_close_daily).abs(),
        (daily_low - prev_close_daily).abs(),
    ], axis=1).max(axis=1)

    atr_daily = tr.rolling(atr_period, min_periods=atr_period).mean().shift(1)
    prev_close_daily = prev_close_daily.shift(0)  # ya es "de ayer" respecto a hoy

    atr_prev = atr_daily.reindex(day.values).to_numpy()
    prev_close = daily_close.shift(1).reindex(day.values).to_numpy()

    atr_prev = pd.Series(atr_prev, index=df.index)
    prev_close = pd.Series(prev_close, index=df.index)
    return atr_prev, prev_close


def indicators(df, atr_period, gap_min, gap_extreme_mult, reversal_frac, stop_atr_mult):
    day, is_first_bar, _ = _session_flags(df)
    atr_prev, prev_close = _daily_atr_and_prevclose(df, day, atr_period)

    atr_safe = atr_prev.replace(0, np.nan)
    gap = (df["open"] - prev_close) / atr_safe
    gap = gap.where(is_first_bar)

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    rev_frac = (df["close"] - df["low"]) / bar_range
    rev_frac = rev_frac.where(is_first_bar)

    gap_max = gap_min * gap_extreme_mult
    stop_level_first_bar = (df["low"] - stop_atr_mult * atr_prev).where(is_first_bar)

    out = pd.DataFrame({
        "atr_prev": atr_prev,
        "prev_close": prev_close,
        "gap": gap,
        "reversal_frac": rev_frac,
        "gap_min_thr": pd.Series(gap_min, index=df.index),
        "gap_max_thr": pd.Series(gap_max, index=df.index),
        "stop_level_first_bar": stop_level_first_bar,
    }, index=df.index)
    return out


def generate_signals(df, atr_period, gap_min, gap_extreme_mult, reversal_frac, stop_atr_mult):
    ind = indicators(df, atr_period, gap_min, gap_extreme_mult, reversal_frac, stop_atr_mult)
    _, is_first_bar, is_last_bar = _session_flags(df)

    gap_max = gap_min * gap_extreme_mult

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()

    gap_vals = ind["gap"].to_numpy()
    rev_vals = ind["reversal_frac"].to_numpy()
    atr_vals = ind["atr_prev"].to_numpy()
    prevclose_vals = ind["prev_close"].to_numpy()
    first_flags = is_first_bar.to_numpy()
    last_flags = is_last_bar.to_numpy()

    in_position = False
    stop_level = np.nan
    target_level = np.nan

    for i in range(n):
        if first_flags[i] and in_position:
            # salvaguarda: una posicion nunca deberia sobrevivir al cierre
            # de sesion, pero si ocurriera se fuerza su cierre antes de
            # evaluar una entrada nueva.
            exits[i - 1] = True
            in_position = False

        if not in_position and first_flags[i]:
            g = gap_vals[i]
            r = rev_vals[i]
            a = atr_vals[i]
            valid = (not np.isnan(g)) and (not np.isnan(r)) and (not np.isnan(a)) and a > 0
            if valid and (g < -gap_min) and (g > -gap_max) and (r > reversal_frac):
                entries[i] = True
                in_position = True
                stop_level = lows[i] - stop_atr_mult * a
                target_level = prevclose_vals[i]
                continue  # las salidas se evaluan desde la barra siguiente

        elif in_position:
            hit_target = (not np.isnan(target_level)) and highs[i] >= target_level
            hit_stop = (not np.isnan(stop_level)) and lows[i] <= stop_level
            if hit_target or hit_stop or last_flags[i]:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits