import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "comp_q": (0.3, 1.5, "float"),
    "stop_k": (0.2, 2.0, "float"),
    "trend_len": (40, 200, "int"),
    "max_bars": (4, 24, "int"),
}

# Ventanas horarias fijas del calendario (UTC), no son parámetros libres:
ASIA_START_HOUR = 0
ASIA_END_HOUR = 6        # rango asiatico = velas horarias [00:00 .. 05:00], ya cerradas a las 06:00
BREAK_START_HOUR = 7
BREAK_END_HOUR = 11      # ventana de ruptura = velas horarias [07:00 .. 10:00]
SESSION_EXIT_HOUR = 16
DAILY_ATR_LEN = 20
HOURLY_ATR_LEN = 20


def _true_range(high, low, close):
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _daily_atr_mapped(df):
    # Vela diaria sintetica a partir de las horarias (solo datos ya cerrados)
    daily = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    daily = daily.dropna(subset=["close"])
    daily_tr = _true_range(daily["high"], daily["low"], daily["close"])
    atr_daily = daily_tr.rolling(DAILY_ATR_LEN, min_periods=DAILY_ATR_LEN).mean()
    # el ATR de un dia solo se conoce integramente una vez que ese dia cerro:
    atr_daily_known = atr_daily.shift(1)
    day_index = df.index.normalize()
    mapped = atr_daily_known.reindex(day_index)
    mapped.index = df.index
    return mapped


def _asian_range(df):
    hour = df.index.hour
    asia_mask = (hour >= ASIA_START_HOUR) & (hour < ASIA_END_HOUR)
    day_index = pd.Series(df.index.normalize(), index=df.index)
    high_masked = df["high"].where(asia_mask)
    low_masked = df["low"].where(asia_mask)
    high_asia_full = high_masked.groupby(day_index).transform("max")
    low_asia_full = low_masked.groupby(day_index).transform("min")
    # el rango asiatico solo esta "cerrado y disponible" a partir de ASIA_END_HOUR;
    # antes de eso se anula para no exponer un maximo/minimo que aun no termino de formarse.
    known_mask = hour >= ASIA_END_HOUR
    high_asia = high_asia_full.where(known_mask)
    low_asia = low_asia_full.where(known_mask)
    return high_asia, low_asia


def indicators(df, comp_q, stop_k, trend_len, max_bars):
    high_asia, low_asia = _asian_range(df)
    range_asia = high_asia - low_asia

    atr_daily_mapped = _daily_atr_mapped(df)
    comp_threshold = comp_q * atr_daily_mapped

    tr_1h = _true_range(df["high"], df["low"], df["close"])
    atr_1h = tr_1h.rolling(HOURLY_ATR_LEN, min_periods=HOURLY_ATR_LEN).mean()

    sma_trend = df["close"].rolling(trend_len, min_periods=trend_len).mean()

    stop_level = high_asia - stop_k * atr_1h

    out = pd.DataFrame(index=df.index)
    out["high_asia"] = high_asia
    out["low_asia"] = low_asia
    out["range_asia"] = range_asia
    out["atr_daily_mapped"] = atr_daily_mapped
    out["comp_threshold"] = comp_threshold
    out["atr_1h"] = atr_1h
    out["sma_trend"] = sma_trend
    out["stop_level"] = stop_level
    return out


def generate_signals(df, comp_q, stop_k, trend_len, max_bars):
    ind = indicators(df, comp_q, stop_k, trend_len, max_bars)

    hour = df.index.hour
    day_index = pd.Series(df.index.normalize(), index=df.index)

    is_compressed = ind["range_asia"] < ind["comp_threshold"]
    in_break_window = (hour >= BREAK_START_HOUR) & (hour < BREAK_END_HOUR)
    breakout_up = df["close"] > ind["high_asia"]
    trend_up = df["close"] > ind["sma_trend"]

    raw_entry = is_compressed & in_break_window & breakout_up & trend_up
    raw_entry = raw_entry.fillna(False)

    # una sola entrada por dia natural: solo la primera vez que se cumple todo
    cum_per_day = raw_entry.groupby(day_index).cumsum()
    entries = raw_entry & (cum_per_day == 1)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = pd.Series(
        np.where(entries.to_numpy(), idx_pos, np.nan), index=df.index
    ).ffill()
    has_entry_yet = ~entry_positions.isna()
    bars_since_entry = idx_pos - entry_positions.to_numpy()

    exit_time_of_day = pd.Series(hour == SESSION_EXIT_HOUR, index=df.index)
    exit_stop = (df["close"] < ind["stop_level"]).fillna(False)
    exit_max_bars = pd.Series(bars_since_entry >= max_bars, index=df.index) & has_entry_yet

    exits = exit_time_of_day | exit_stop | exit_max_bars

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits