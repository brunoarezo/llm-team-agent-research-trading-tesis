import pandas as pd
import numpy as np

PARAM_SPACE = {
    "K": (2, 10, "int"),
    "H": (6, 24, "int"),
    "ventana_atr": (5, 40, "int"),
    "umbral_atr": (0.05, 1.0, "float"),
    "stop_atr": (0.3, 3.0, "float"),
}

# Apertura de la sesión europea (Xetra) declarada en UTC. Constante fija del
# instrumento (gdaxi), no es un parámetro libre de la estrategia.
_SESSION_OPEN_HOUR_UTC = 7


def _session_calc(df, K, H, ventana_atr):
    idx = df.index
    hours = np.asarray(idx.hour)
    in_session = pd.Series(hours >= _SESSION_OPEN_HOUR_UTC, index=idx)
    dates = pd.Series(idx.date, index=idx)

    # posición de la barra dentro de la sesión europea (solo barras >= apertura)
    sub_dates = dates[in_session.values]
    bar_idx_sub = sub_dates.groupby(sub_dates).cumcount()
    bar_idx = pd.Series(np.nan, index=idx)
    bar_idx.loc[in_session.values] = bar_idx_sub.values

    seg_mask = in_session & (bar_idx < K)
    entry_mask = in_session & (bar_idx == (K - 1))
    forced_exit_mask = in_session & (bar_idx == (H - 1))

    # tramo de apertura del día: máximo, mínimo y precio de apertura de sesión
    seg_high_raw = df["high"].where(seg_mask)
    seg_low_raw = df["low"].where(seg_mask)
    open_at_start = df["open"].where(in_session & (bar_idx == 0))

    seg_high_by_day = seg_high_raw.groupby(dates).transform("max")
    seg_low_by_day = seg_low_raw.groupby(dates).transform("min")
    seg_open_by_day = open_at_start.groupby(dates).transform("max")

    close_at_entry = df["close"].where(entry_mask)
    entry_price_by_day = close_at_entry.groupby(dates).transform("max")

    # máximo del tramo equivalente de la SESIÓN ANTERIOR (sin look-ahead)
    day_seg_high = seg_high_raw.groupby(dates).max()
    day_seg_high_prev = day_seg_high.shift(1)
    prev_seg_high = dates.map(day_seg_high_prev)

    # ATR diario estimado sobre 'ventana_atr' sesiones previas completas
    daily = df.resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna(subset=["close"])
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(ventana_atr, min_periods=ventana_atr).mean()
    atr_daily_shifted = atr_daily.shift(1)  # solo sesiones ya cerradas
    atr_map = pd.Series(atr_daily_shifted.values, index=daily.index.date)
    atr_series = dates.map(atr_map)

    segment_return = df["close"] - seg_open_by_day
    atr_safe = atr_series.where(atr_series > 0)
    ratio = segment_return / atr_safe

    return {
        "in_session": in_session,
        "bar_idx": bar_idx,
        "entry_mask": entry_mask,
        "forced_exit_mask": forced_exit_mask,
        "seg_low_by_day": seg_low_by_day,
        "seg_open_by_day": seg_open_by_day,
        "entry_price_by_day": entry_price_by_day,
        "prev_seg_high": prev_seg_high,
        "atr_series": atr_series,
        "segment_return": segment_return,
        "ratio": ratio,
    }


def indicators(df, K, H, ventana_atr, umbral_atr, stop_atr):
    c = _session_calc(df, K, H, ventana_atr)

    out = pd.DataFrame(index=df.index)
    out["bar_idx"] = c["bar_idx"]
    out["session_open"] = c["seg_open_by_day"]
    out["segment_return"] = c["segment_return"]
    out["atr_daily_est"] = c["atr_series"]
    out["ratio_return_atr"] = c["ratio"]
    out["prev_session_seg_high"] = c["prev_seg_high"]
    out["session_seg_low"] = c["seg_low_by_day"]
    out["entry_price_ref"] = c["entry_price_by_day"]
    out["stop_level"] = c["entry_price_by_day"] - stop_atr * c["atr_series"]
    return out


def generate_signals(df, K, H, ventana_atr, umbral_atr, stop_atr):
    c = _session_calc(df, K, H, ventana_atr)

    condition_a = c["ratio"] > umbral_atr
    condition_b = df["close"] > c["prev_seg_high"]

    entries = (c["entry_mask"] & condition_a & condition_b).fillna(False).astype(bool)

    after_segment = c["in_session"] & (c["bar_idx"] >= K)
    exit_invalidation = after_segment & (df["close"] < c["seg_low_by_day"])
    stop_level = c["entry_price_by_day"] - stop_atr * c["atr_series"]
    exit_stop = after_segment & (df["close"] < stop_level)

    exits = (c["forced_exit_mask"] | exit_invalidation | exit_stop).fillna(False).astype(bool)

    return entries, exits