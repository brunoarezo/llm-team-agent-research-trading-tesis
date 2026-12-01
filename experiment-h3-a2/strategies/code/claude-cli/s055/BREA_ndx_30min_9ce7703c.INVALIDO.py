import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bars": (1, 12, "int"),        # nº de barras de 30min que definen el rango de apertura
    "k_atr": (0.5, 3.0, "float"),    # amplitud máxima del rango de apertura = k_atr * ATR diario
    "atr_period": (5, 30, "int"),    # periodo del ATR diario (en días)
    "hold_max": (1, 26, "int"),      # nº máximo de barras en posición
    "stop_frac": (0.0, 1.0, "float"),# nivel del stop lógico dentro del rango de apertura (0=min,1=max)
}


def _compute(df, n_bars, k_atr, atr_period, hold_max, stop_frac):
    """Calcula todos los elementos intermedios necesarios, sin usar datos futuros."""
    day = df.index.normalize()
    bar_num = df.groupby(day).cumcount()
    total_bars_day = df.groupby(day)["close"].transform("size")

    # --- Rango de apertura: solo usa las primeras n_bars barras de cada sesión ---
    is_first_n = bar_num < n_bars
    high_first = df["high"].where(is_first_n)
    low_first = df["low"].where(is_first_n)
    or_high = high_first.groupby(day).transform("max")
    or_low = low_first.groupby(day).transform("min")
    or_width = or_high - or_low
    mid = or_low + stop_frac * or_width

    # El rango de apertura solo "se conoce" a partir de que termina la barra n_bars-1
    known = bar_num >= n_bars

    # --- ATR diario "equivalente", calculado solo con información de días anteriores ---
    daily = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna(
        subset=["high", "low", "close"]
    )
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_period).mean()
    # se desplaza un día: al operar hoy solo se conoce el ATR calculado con días pasados
    atr_daily_known = atr_daily.shift(1)
    atr_for_bar = pd.Series(day.map(atr_daily_known), index=df.index)

    range_ok = or_width < (k_atr * atr_for_bar)

    # --- Ruptura: cierre por encima del máximo del rango de apertura ---
    breakout_raw = known & range_ok & (df["close"] > or_high)
    breakout_cum = breakout_raw.groupby(day).cumsum()
    first_breakout = breakout_raw & (breakout_cum == 1)

    # --- barras transcurridas desde la última entrada (reseteado cada sesión) ---
    idx_arr = np.arange(len(df))
    entry_idx_raw = pd.Series(
        np.where(first_breakout.values, idx_arr, np.nan), index=df.index
    )
    last_entry_idx = entry_idx_raw.groupby(day).ffill()
    bars_since_entry = idx_arr - last_entry_idx.values
    has_entry_today = last_entry_idx.notna()

    last_bar = bar_num == (total_bars_day - 1)
    stop_hit = has_entry_today & (df["close"] < mid)
    hold_exit = has_entry_today & (bars_since_entry >= hold_max)

    exits_raw = stop_hit | last_bar | hold_exit

    out = pd.DataFrame(index=df.index)
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["or_width"] = or_width
    out["mid_stop"] = mid
    out["atr_daily"] = atr_for_bar
    out["range_ok"] = range_ok
    out["bar_num"] = bar_num
    out["bars_since_entry"] = bars_since_entry
    out["entries"] = first_breakout
    out["exits"] = exits_raw
    return out


def indicators(df, n_bars, k_atr, atr_period, hold_max, stop_frac):
    res = _compute(df, n_bars, k_atr, atr_period, hold_max, stop_frac)
    return res[
        ["or_high", "or_low", "or_width", "mid_stop", "atr_daily", "range_ok", "bar_num", "bars_since_entry"]
    ]


def generate_signals(df, n_bars, k_atr, atr_period, hold_max, stop_frac):
    res = _compute(df, n_bars, k_atr, atr_period, hold_max, stop_frac)
    entries = res["entries"].fillna(False).astype(bool)
    exits = res["exits"].fillna(False).astype(bool)
    return entries, exits