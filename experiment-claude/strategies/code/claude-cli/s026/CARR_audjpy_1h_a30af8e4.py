import pandas as pd

PARAM_SPACE = {
    "atr_period": (10, 40, "int"),       # ventana del ATR de calma/stop (centro ~24)
    "median_window": (150, 350, "int"),  # ventana de la mediana histórica del ATR (centro ~250)
    "calm_mult": (0.5, 2.0, "float"),    # q: umbral de calma sobre la mediana del ATR (centro ~1.25)
    "sma_period": (50, 200, "int"),      # media móvil de tendencia de carry (centro ~100)
    "stop_mult": (1.0, 4.0, "float"),    # s: stop en múltiplos de ATR (centro ~2.5)
}


def indicators(df, atr_period, median_window, calm_mult, sma_period, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_median = atr.rolling(median_window, min_periods=median_window).median()
    sma = close.rolling(sma_period, min_periods=sma_period).mean()

    calm_ratio = atr / atr_median
    trend_ratio = close / sma

    hour = pd.Series(df.index.hour, index=df.index)
    is_entry_hour = (hour == 23)
    calm_ok = calm_ratio < calm_mult
    trend_ok = close > sma
    raw_entry = is_entry_hour & calm_ok & trend_ok

    entry_price = close.where(raw_entry)
    entry_atr = atr.where(raw_entry)

    # Ventana fija de mantenimiento: de la barra de 23:00 a la de 07:00 (8 barras despues de la entrada).
    hold_bars = 8
    entry_price_active = entry_price.ffill(limit=hold_bars)
    entry_atr_active = entry_atr.ffill(limit=hold_bars)
    stop_level = entry_price_active - stop_mult * entry_atr_active

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["calm_ratio"] = calm_ratio
    out["sma"] = sma
    out["trend_ratio"] = trend_ratio
    out["entry_price_active"] = entry_price_active
    out["stop_level"] = stop_level
    out["hour"] = hour
    return out


def generate_signals(df, atr_period, median_window, calm_mult, sma_period, stop_mult):
    ind = indicators(df, atr_period, median_window, calm_mult, sma_period, stop_mult)

    hour = ind["hour"]
    is_entry_hour = (hour == 23)
    calm_ok = ind["calm_ratio"] < calm_mult
    trend_ok = df["close"] > ind["sma"]

    raw_entry = (is_entry_hour & calm_ok & trend_ok).fillna(False)

    is_exit_hour = (hour == 7)
    in_position = ind["entry_price_active"].notna()
    stop_hit = ((df["low"] <= ind["stop_level"]) & in_position).fillna(False)

    entries = raw_entry.astype(bool)
    exits = (is_exit_hour | stop_hit).fillna(False).astype(bool)

    return entries, exits