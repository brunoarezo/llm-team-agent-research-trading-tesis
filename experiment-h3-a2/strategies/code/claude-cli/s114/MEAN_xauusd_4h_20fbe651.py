import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_period": (10, 60, "int"),
    "lookback_hi": (5, 40, "int"),
    "drop_atr": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "fast_period": (2, 20, "int"),
}


def indicators(df, trend_period, lookback_hi, drop_atr, atr_n, fast_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Tendencia de fondo: SMA larga y su valor de hace medio periodo (pendiente)
    sma_trend = close.rolling(trend_period).mean()
    slope_lag = max(trend_period // 2, 1)
    sma_trend_prev = sma_trend.shift(slope_lag)

    # Media rápida para la salida por recuperación
    sma_fast = close.rolling(fast_period).mean()

    # ATR (True Range clásico, sin usar información futura)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Máximo de las lookback_hi barras ANTERIORES (excluye la barra actual)
    rolling_high = high.rolling(lookback_hi).max().shift(1)
    drop_from_high = rolling_high - close
    drop_threshold = drop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_prev"] = sma_trend_prev
    out["sma_fast"] = sma_fast
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["drop_from_high"] = drop_from_high
    out["drop_threshold"] = drop_threshold
    out["uptrend"] = sma_trend > sma_trend_prev
    out["deep_pullback"] = drop_from_high >= drop_threshold
    out["turn_up"] = close > prev_close
    return out


def generate_signals(df, trend_period, lookback_hi, drop_atr, atr_n, fast_period):
    ind = indicators(df, trend_period, lookback_hi, drop_atr, atr_n, fast_period)

    close = df["close"].to_numpy()
    sma_fast = ind["sma_fast"].to_numpy()
    atr = ind["atr"].to_numpy()
    uptrend = ind["uptrend"].to_numpy()
    deep_pullback = ind["deep_pullback"].to_numpy()
    turn_up = ind["turn_up"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hold_max = 30  # barras máximas en posición (constante interna, no libre)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1

            recovered = (not np.isnan(sma_fast[i])) and close[i] > sma_fast[i]
            stopped = (not np.isnan(entry_atr)) and close[i] < entry_price - drop_atr * entry_atr
            timed_out = bars_in_trade >= hold_max

            if recovered or stopped or timed_out:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
        else:
            valid = bool(uptrend[i]) and bool(deep_pullback[i]) and bool(turn_up[i])
            valid = valid and not np.isnan(atr[i])

            if valid:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s