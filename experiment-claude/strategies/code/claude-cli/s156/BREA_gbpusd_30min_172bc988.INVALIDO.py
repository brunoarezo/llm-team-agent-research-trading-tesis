import numpy as np
import pandas as pd

PARAM_SPACE = {
    "rango_max_atr": (0.10, 0.60, "float"),
    "buffer_atr": (0.0, 0.5, "float"),
    "tp_mult": (0.5, 3.0, "float"),
    "hora_limite": (8, 16, "int"),
    "atr30_period": (10, 40, "int"),
}


def _minute_of_day(idx):
    return idx.hour * 60 + idx.minute


def indicators(df, rango_max_atr, buffer_atr, tp_mult, hora_limite, atr30_period):
    idx = df.index
    high = df["high"]
    low = df["low"]
    close = df["close"]

    minute_of_day = _minute_of_day(idx)
    day = idx.normalize()
    day_key = pd.Series(day, index=df.index)

    # --- Rango asiático (00:00-07:00), congelado y usado solo desde 07:00 ---
    asian_mask = minute_of_day < 7 * 60
    high_asian_only = high.where(asian_mask)
    low_asian_only = low.where(asian_mask)

    asian_high = high_asian_only.groupby(day_key).transform("max")
    asian_low = low_asian_only.groupby(day_key).transform("min")
    asian_range = asian_high - asian_low

    # --- ATR(14) diario, usando el valor del día anterior completo ---
    daily = pd.DataFrame(
        {
            "high": df["high"].resample("D").max(),
            "low": df["low"].resample("D").min(),
            "close": df["close"].resample("D").last(),
        }
    ).dropna(subset=["close"])

    prev_close_d = daily["close"].shift(1)
    tr_d = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close_d).abs(),
            (daily["low"] - prev_close_d).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr_d.rolling(14, min_periods=14).mean()
    atr_daily_prev = atr_daily.shift(1)  # valor conocido al abrir el día siguiente

    atr_daily_prev_aligned = atr_daily_prev.reindex(day)
    atr_daily_prev_aligned.index = df.index

    # --- ATR de 30min sobre barras cerradas previas a la barra actual ---
    prev_close_30 = close.shift(1)
    tr_30 = pd.concat(
        [
            high - low,
            (high - prev_close_30).abs(),
            (low - prev_close_30).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr30 = tr_30.rolling(atr30_period, min_periods=atr30_period).mean()
    atr30_ref = atr30.shift(1)  # ATR de las últimas N barras cerradas antes de esta

    breakout_level = asian_high + buffer_atr * atr30_ref
    range_filter_ok = asian_range < (rango_max_atr * atr_daily_prev_aligned)

    # --- Precio de entrada y objetivo (solo se conocen desde la barra de entrada) ---
    entry_window_mask = (minute_of_day >= 7 * 60) & (minute_of_day < hora_limite * 60)
    breakout_condition = entry_window_mask & range_filter_ok.fillna(False) & (close > breakout_level)
    cum_per_day = breakout_condition.astype(int).groupby(day_key).cumsum()
    first_entry = breakout_condition & (cum_per_day == 1)

    entry_price = close.where(first_entry).groupby(day_key).ffill()
    target_price = entry_price + tp_mult * asian_range

    out = pd.DataFrame(index=df.index)
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["asian_range"] = asian_range
    out["atr_daily_prev"] = atr_daily_prev_aligned
    out["atr30"] = atr30
    out["atr30_ref"] = atr30_ref
    out["breakout_level"] = breakout_level
    out["range_filter_ok"] = range_filter_ok.astype(float)
    out["entry_price"] = entry_price
    out["target_price"] = target_price
    return out


def generate_signals(df, rango_max_atr, buffer_atr, tp_mult, hora_limite, atr30_period):
    ind = indicators(df, rango_max_atr, buffer_atr, tp_mult, hora_limite, atr30_period)

    idx = df.index
    close = df["close"]
    minute_of_day = _minute_of_day(idx)
    day = idx.normalize()
    day_key = pd.Series(day, index=df.index)

    entry_window_mask = (minute_of_day >= 7 * 60) & (minute_of_day < hora_limite * 60)
    range_filter_ok = ind["range_filter_ok"].fillna(0.0) > 0.5
    breakout_condition = entry_window_mask & range_filter_ok & (close > ind["breakout_level"])

    cum_per_day = breakout_condition.astype(int).groupby(day_key).cumsum()
    entries = breakout_condition & (cum_per_day == 1)

    tp_hit = close >= ind["target_price"]
    fail_breakout = close < ind["asian_high"]
    forced_exit = minute_of_day == (21 * 60 - 30)

    exits = (tp_hit.fillna(False) | fail_breakout.fillna(False) | forced_exit) & (~entries)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits