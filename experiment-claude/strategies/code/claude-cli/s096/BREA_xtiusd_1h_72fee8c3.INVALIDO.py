import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "comp_mult": (1.0, 4.0, "float"),
    "n_trend": (20, 150, "int"),
    "atr_stop": (0.5, 4.0, "float"),
}

REWARD_RISK = 2.0      # ratio objetivo/stop, fijo (no es parámetro libre)
HOLD_MAX_BARS = 90     # límite de barras en posición, fijo (no es parámetro libre)


def indicators(df, n_rango, atr_n, comp_mult, n_trend, atr_stop):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Máximo/mínimo de las n_rango barras PREVIAS a la actual: no incluyen la barra
    # en curso, así que la barra de ruptura nunca contamina su propia medida de rango.
    roll_high_prior = high.shift(1).rolling(n_rango).max()
    roll_low_prior = low.shift(1).rolling(n_rango).min()
    range_n = roll_high_prior - roll_low_prior

    # Media del ATR sobre esa misma ventana de n_rango barras previas (tampoco
    # incluye la barra actual).
    atr_avg = atr.shift(1).rolling(n_rango).mean()

    compression_ratio = range_n / atr_avg
    compression = (compression_ratio <= comp_mult).astype(float)

    sma_trend = close.rolling(n_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["range_n"] = range_n
    out["atr_avg"] = atr_avg
    out["compression_ratio"] = compression_ratio
    out["compression"] = compression
    out["sma_trend"] = sma_trend
    out["breakout_level"] = roll_high_prior
    return out


def generate_signals(df, n_rango, atr_n, comp_mult, n_trend, atr_stop):
    ind = indicators(df, n_rango, atr_n, comp_mult, n_trend, atr_stop)

    close = df["close"]
    atr = ind["atr"]
    breakout_level = ind["breakout_level"]
    compression = ind["compression"] > 0
    sma_trend = ind["sma_trend"]

    # La compresión exigida es la observada en la barra inmediatamente anterior
    # a la ruptura (compression ya usa datos hasta i-1; con este shift adicional
    # queda evaluada "un paso antes" de la barra de entrada, sin solaparse nunca
    # con la propia barra de ruptura).
    compression_prev_bar = compression.shift(1).fillna(False).astype(bool)

    breakout = close > breakout_level
    trend_ok = close > sma_trend

    valid = (
        breakout_level.notna()
        & atr.notna()
        & sma_trend.notna()
        & ind["compression_ratio"].notna()
    )

    raw_entry = (breakout & compression_prev_bar & trend_ok & valid).fillna(False)

    n = len(df)
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    entry_ok_arr = raw_entry.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entry_ok_arr[i]:
                in_position = True
                entries[i] = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            price = close_arr[i]
            target = entry_price + REWARD_RISK * atr_stop * entry_atr
            stop = entry_price - atr_stop * entry_atr
            hit_target = price >= target
            hit_stop = price <= stop
            hit_time = bars_in_trade >= HOLD_MAX_BARS
            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits