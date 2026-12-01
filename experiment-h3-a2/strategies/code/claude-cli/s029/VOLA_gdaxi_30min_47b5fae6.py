import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_atr_period": (10, 40, "int"),     # sesiones para la media del gap absoluto (ATR_gap)
    "gap_threshold": (0.3, 1.0, "float"),  # multiplicador k: gap < -k * ATR_gap
    "rejection_frac": (0.5, 0.85, "float"),# fracción del rango donde debe cerrar la barra (rechazo del mínimo)
    "vol_lookback": (10, 40, "int"),       # sesiones para la mediana de volumen de la barra de apertura
    "hold_bars": (4, 16, "int"),           # barras de 30min máximas en la posición
}

_OPEN_TIME = pd.Timestamp("08:00").time()
_CUTOFF_TIME = pd.Timestamp("22:00").time()
_ATR_PERIOD = 20  # ATR(20) de 30min, fijo según el enunciado de salida/stop


def indicators(df, gap_atr_period, gap_threshold, rejection_frac, vol_lookback, hold_bars):
    idx_time = pd.Index(df.index.time)
    idx_date = pd.Series(df.index.date, index=df.index)

    is_open_bar = pd.Series(idx_time == _OPEN_TIME, index=df.index)

    # --- cierre de la sesión previa (última barra antes de 22:00 CET) ---
    before_cutoff = pd.Series(idx_time < _CUTOFF_TIME, index=df.index)
    close_before_cutoff = df["close"].where(before_cutoff)
    daily_last_close = close_before_cutoff.groupby(idx_date).last()  # index = fecha, skipna por defecto
    prev_session_close_by_date = daily_last_close.shift(1)           # solo información de días anteriores
    prev_close = idx_date.map(prev_session_close_by_date)

    # --- gap de apertura europea (solo definido en la barra de apertura) ---
    gap = (df["open"] / prev_close - 1.0).where(is_open_bar)
    gap_points = (df["open"] - prev_close).where(is_open_bar)  # negativo si el gap es a la baja

    # --- ATR_gap: media móvil causal de |gap| sobre sesiones ANTERIORES ---
    gap_open_by_date = pd.Series(np.where(is_open_bar, gap, np.nan), index=df.index)
    gap_daily = gap_open_by_date.groupby(idx_date).first()
    atr_gap_daily = (
        gap_daily.abs()
        .rolling(gap_atr_period, min_periods=gap_atr_period)
        .mean()
        .shift(1)  # excluye el gap del propio día
    )
    atr_gap = idx_date.map(atr_gap_daily)

    # --- posición del cierre dentro del rango de la barra (rechazo del mínimo) ---
    rng = df["high"] - df["low"]
    close_position = pd.Series(
        np.where(rng.values > 0, (df["close"].values - df["low"].values) / np.where(rng.values > 0, rng.values, 1.0), 0.5),
        index=df.index,
    )

    # --- mediana causal de volumen de las primeras barras (excluyendo la del propio día) ---
    vol_open_by_date = pd.Series(np.where(is_open_bar, df["volume"], np.nan), index=df.index)
    vol_daily = vol_open_by_date.groupby(idx_date).first()
    vol_median_daily = vol_daily.rolling(vol_lookback, min_periods=vol_lookback).median().shift(1)
    vol_median = idx_date.map(vol_median_daily)

    # --- ATR(20) causal de 30min para el stop ---
    prev_close_bar = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close_bar).abs(),
            (df["low"] - prev_close_bar).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    out = pd.DataFrame(index=df.index)
    out["is_open_bar"] = is_open_bar.astype(float)
    out["gap"] = gap
    out["gap_points"] = gap_points
    out["atr_gap"] = atr_gap
    out["close_position"] = close_position
    out["vol_median"] = vol_median
    out["volume"] = df["volume"]
    out["atr20"] = atr20
    out["entry_low"] = df["low"]
    out["entry_open"] = df["open"]
    return out


def generate_signals(df, gap_atr_period, gap_threshold, rejection_frac, vol_lookback, hold_bars):
    ind = indicators(df, gap_atr_period, gap_threshold, rejection_frac, vol_lookback, hold_bars)

    is_open = ind["is_open_bar"] > 0.5
    cond_gap = ind["gap"].notna() & ind["atr_gap"].notna() & (ind["gap"] < -gap_threshold * ind["atr_gap"])
    cond_rejection = ind["close_position"] > rejection_frac
    cond_volume = ind["vol_median"].notna() & (ind["volume"] > ind["vol_median"])
    cond_atr_ready = ind["atr20"].notna()

    raw_entries = (is_open & cond_gap & cond_rejection & cond_volume & cond_atr_ready).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    entry_low_arr = ind["entry_low"].to_numpy()
    entry_open_arr = ind["entry_open"].to_numpy()
    gap_points_arr = ind["gap_points"].to_numpy()
    atr20_arr = ind["atr20"].to_numpy()
    entries_arr = raw_entries.to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_idx
            hit_time = bars_since_entry >= hold_bars
            hit_target = close[i] >= target_price
            hit_stop = close[i] < stop_price
            if hit_time or hit_target or hit_stop:
                exits[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            gp = gap_points_arr[i]
            if np.isnan(gp):
                gp = 0.0
            target_price = entry_open_arr[i] + 0.6 * abs(gp)
            stop_price = entry_low_arr[i] - 0.5 * atr20_arr[i]

    entries = raw_entries
    exits = pd.Series(exits, index=df.index)
    return entries, exits