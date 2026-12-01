import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Reversion posterior al fixing de Londres en EURUSD (solo largo)
#
# Se asume que el DataFrame llega indexado en hora de Londres (o ya alineado
# a esa zona horaria) y que cada timestamp representa el CIERRE de la barra
# de 15 minutos (p.ej. la barra que cierra a las 16:00 tiene index=16:00).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "fix_window_bars": (2, 12, "int"),   # barras de 15' antes del fix usadas para medir el desplazamiento (30-180 min)
    "k": (0.5, 3.0, "float"),            # umbral de desplazamiento anómalo, en unidades de ATR
    "atr_period": (5, 30, "int"),        # ventana del ATR (volatilidad realizada)
    "hold_bars": (2, 20, "int"),         # barras de 15' que se mantiene la posicion (30-300 min)
    "stop_atr": (0.5, 4.0, "float"),     # stop de perdida, en multiplos de ATR
}


def indicators(df, fix_window_bars, k, atr_period, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # --- ATR causal (Wilder simplificado con media movil simple) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # --- Barra que cierra en el fixing de Londres (16:00) ---
    idx = df.index
    is_fix_bar = pd.Series(
        (idx.hour == 16) & (idx.minute == 0), index=idx
    )

    # --- Nivel de referencia previo al desplazamiento y desplazamiento normalizado ---
    close_pre_fix = close.shift(fix_window_bars)
    displacement = close - close_pre_fix
    r_fix = displacement / atr.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "close_pre_fix": close_pre_fix,
            "r_fix": r_fix,
            "is_fix_bar": is_fix_bar,
        },
        index=idx,
    )
    return out


def generate_signals(df, fix_window_bars, k, atr_period, hold_bars, stop_atr):
    ind = indicators(df, fix_window_bars, k, atr_period, hold_bars, stop_atr)

    idx = df.index
    close = df["close"]
    open_ = df["open"]

    atr = ind["atr"]
    r_fix = ind["r_fix"]
    close_pre_fix = ind["close_pre_fix"]
    is_fix_bar = ind["is_fix_bar"]

    # --- Condicion de entrada evaluada EN la barra del fixing ---
    entry_at_fix = (
        is_fix_bar
        & r_fix.notna()
        & atr.notna()
        & (r_fix < -k)
    )

    # --- Exclusion: dias con hueco de apertura semanal (lunes con gap grande) ---
    day = pd.Series(idx.date, index=idx)
    is_new_day = day != day.shift(1)
    is_monday = pd.Series(idx.dayofweek, index=idx) == 0
    prev_close = close.shift(1)
    open_gap = (open_ - prev_close).abs()
    atr_prev = atr.shift(1)  # solo volatilidad conocida antes de la apertura del dia
    weekly_gap_bar = (
        is_new_day
        & is_monday
        & open_gap.notna()
        & atr_prev.notna()
        & (open_gap > atr_prev)
    )
    day_key = day.astype(str)
    weekly_gap_day = weekly_gap_bar.groupby(day_key).transform("max").astype(bool)

    # --- Exclusion: ultimos dos dias habiles del año (informacion de calendario, no de precio) ---
    years = np.asarray(idx.year)
    months = np.asarray(idx.month)
    dows = np.asarray(idx.dayofweek)
    dates_arr = np.asarray(idx.date)

    excluded_dates = set()
    for yr in np.unique(years):
        mask_dec_bday = (years == yr) & (months == 12) & (dows < 5)
        dec_dates = np.unique(dates_arr[mask_dec_bday])
        if len(dec_dates) > 0:
            excluded_dates.update(dec_dates[-2:])
    is_year_end_day = day.isin(excluded_dates)

    excluded_day = (weekly_gap_day | is_year_end_day)

    entry_at_fix_filtered = entry_at_fix & (~excluded_day)

    # --- La entrada real ocurre en la APERTURA de la barra siguiente al fixing ---
    entry_signal = entry_at_fix_filtered.shift(1).fillna(False).astype(bool)
    reference_level = close_pre_fix.shift(1)  # nivel previo al desplazamiento, disponible en la barra de entrada
    atr_at_entry = atr.shift(1)

    n = len(df)
    close_arr = close.to_numpy()
    open_arr = open_.to_numpy()
    entry_sig_arr = entry_signal.to_numpy()
    ref_arr = reference_level.to_numpy()
    atr_arr = atr_at_entry.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    ref_level = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            recovered = close_arr[i] >= ref_level
            stopped = close_arr[i] <= stop_price
            timed_out = bars_held >= hold_bars
            if recovered or stopped or timed_out:
                exits_arr[i] = True
                in_position = False
        else:
            if (
                entry_sig_arr[i]
                and not np.isnan(ref_arr[i])
                and not np.isnan(atr_arr[i])
            ):
                entries_arr[i] = True
                in_position = True
                entry_i = i
                entry_price = open_arr[i]
                ref_level = ref_arr[i]
                stop_price = entry_price - stop_atr * atr_arr[i]

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)
    return entries, exits