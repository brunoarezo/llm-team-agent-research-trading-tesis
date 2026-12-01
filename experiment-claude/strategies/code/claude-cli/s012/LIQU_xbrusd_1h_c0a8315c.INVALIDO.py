import pandas as pd
import numpy as np

PARAM_SPACE = {
    "g": (0.3, 3.0, "float"),
    "atr_period": (5, 40, "int"),
    "min_gap_hours": (12.0, 60.0, "float"),
    "n_lookback": (4, 26, "int"),
    "exit_hour": (8, 20, "int"),
}


def _compute(df, g, atr_period, min_gap_hours, n_lookback, exit_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # --- ATR de 20 dias (parametrizable) usando solo dias ya cerrados ---
    daily_high = high.resample("1D").max()
    daily_low = low.resample("1D").min()
    daily_close = close.resample("1D").last()
    prev_daily_close = daily_close.shift(1)

    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_daily_close).abs(),
            (daily_low - prev_daily_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_period, min_periods=atr_period).mean()
    # se desplaza un dia: el ATR "vigente" en un dia D solo usa dias cerrados < D
    atr_daily_shifted = atr_daily.shift(1)
    atr_hourly = atr_daily_shifted.reindex(df.index, method="ffill")

    # --- deteccion de la reapertura semanal (gap de tiempo entre barras) ---
    gap_hours = df.index.to_series().diff().dt.total_seconds() / 3600.0
    is_reopen = (gap_hours > min_gap_hours).fillna(False)

    group_id = is_reopen.cumsum()
    bar_in_week = df.groupby(group_id).cumcount()
    third_bar = bar_in_week == 2

    # --- close del viernes (ultimo close antes del gap), difundido a toda la semana ---
    prev_close_before_gap = close.shift(1)
    friday_close = prev_close_before_gap.groupby(group_id).transform("first")

    gap = close - friday_close
    gap_norm = gap / atr_hourly

    # --- filtro de volumen: suma de tics de las 3 primeras barras vs mediana previa ---
    vol_sum_3 = volume.rolling(3, min_periods=3).sum()

    third_idx = df.index[third_bar]
    vol3_sub = vol_sum_3.loc[third_idx]
    prev_median_sub = vol3_sub.shift(1).rolling(n_lookback, min_periods=3).median()

    prev_median_full = pd.Series(np.nan, index=df.index)
    prev_median_full.loc[third_idx] = prev_median_sub.values

    # --- nivel de entrada y stop, difundidos hacia adelante dentro de la misma semana ---
    entry_close_at_third = close.where(third_bar)
    entry_close_ffill = entry_close_at_third.groupby(group_id).transform(
        lambda s: s.ffill()
    )
    atr_at_third = atr_hourly.where(third_bar)
    atr_at_entry_ffill = atr_at_third.groupby(group_id).transform(lambda s: s.ffill())

    stop_level = entry_close_ffill - g * atr_at_entry_ffill

    out = pd.DataFrame(index=df.index)
    out["atr_hourly"] = atr_hourly
    out["is_reopen"] = is_reopen.astype(int)
    out["bar_in_week"] = bar_in_week
    out["third_bar"] = third_bar.astype(int)
    out["friday_close"] = friday_close
    out["gap"] = gap
    out["gap_norm"] = gap_norm
    out["vol_sum_3"] = vol_sum_3
    out["vol_sum_3_median_prev"] = prev_median_full
    out["entry_close_ffill"] = entry_close_ffill
    out["stop_level"] = stop_level
    out["exit_hour_flag"] = (df.index.hour == exit_hour).astype(int)

    return out, third_bar, group_id, bar_in_week, friday_close, stop_level


def indicators(df, g, atr_period, min_gap_hours, n_lookback, exit_hour):
    out, *_ = _compute(df, g, atr_period, min_gap_hours, n_lookback, exit_hour)
    return out


def generate_signals(df, g, atr_period, min_gap_hours, n_lookback, exit_hour):
    out, third_bar, group_id, bar_in_week, friday_close, stop_level = _compute(
        df, g, atr_period, min_gap_hours, n_lookback, exit_hour
    )

    gap_norm = out["gap_norm"]
    vol_sum_3 = out["vol_sum_3"]
    vol_median_prev = out["vol_sum_3_median_prev"]

    displaced_down = gap_norm < -g
    low_participation = vol_sum_3 < vol_median_prev

    entries = (third_bar & displaced_down & low_participation).fillna(False)
    entries = entries.astype(bool)

    time_exit = (df.index.hour == exit_hour) & (bar_in_week > 2)
    recover_exit = (df["close"] >= friday_close).fillna(False)
    stop_exit = (df["close"] <= stop_level).fillna(False)

    exits = (time_exit | recover_exit | stop_exit).fillna(False)
    exits = exits.astype(bool)

    return entries, exits