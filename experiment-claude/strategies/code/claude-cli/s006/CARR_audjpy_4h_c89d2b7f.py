import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_len": (20, 120, "int"),
    "vol_ref": (200, 800, "int"),
    "trend_len": (100, 400, "int"),
    "atr_mult": (2.0, 6.0, "float"),
}


def indicators(df, vol_len, vol_ref, trend_len, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_len).std()
    vol_median_ref = realized_vol.rolling(vol_ref).median()

    trend_ma = close.rolling(trend_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr60 = tr.rolling(60).mean()

    calm_regime = realized_vol < vol_median_ref
    above_trend = close > trend_ma
    stop_level = close - atr_mult * atr60

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_median_ref"] = vol_median_ref
    out["trend_ma"] = trend_ma
    out["atr60"] = atr60
    out["stop_level"] = stop_level
    out["calm_regime"] = calm_regime.astype(float)
    out["above_trend"] = above_trend.astype(float)

    return out


def generate_signals(df, vol_len, vol_ref, trend_len, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_len).std()
    vol_median_ref = realized_vol.rolling(vol_ref).median()

    trend_ma = close.rolling(trend_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr60 = tr.rolling(60).mean()

    calm_regime = realized_vol < vol_median_ref
    above_trend = close > trend_ma

    # Condición de mantenimiento en largo: régimen de calma vigente Y tendencia alcista.
    long_condition = (calm_regime & above_trend).fillna(False)

    # Entrada: transición de falso a verdadero de la condición conjunta.
    entries = long_condition & (~long_condition.shift(1).fillna(False))

    # Salida por ruptura de régimen (vol por encima de mediana, o precio bajo la media de tendencia).
    regime_broken = (~long_condition) & (long_condition.shift(1).fillna(False))

    # Stop duro: cierre por debajo de entrada - atr_mult * ATR60.
    # Se rastrea el nivel de stop desde la última entrada, sin usar información futura.
    entry_price = close.where(entries).ffill()
    entry_atr = atr60.where(entries).ffill()
    stop_price = entry_price - atr_mult * entry_atr
    stop_hit = (close < stop_price) & entry_price.notna()

    exits = (regime_broken | stop_hit).fillna(False)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits