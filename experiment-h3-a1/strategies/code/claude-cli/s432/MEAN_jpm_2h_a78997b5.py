import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (3, 15, "int"),
    "drop_atr": (0.5, 3.0, "float"),
    "hold_bars": (2, 15, "int"),
    "trend_len": (0, 250, "int"),
}


def _atr(df, lookback):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(lookback, min_periods=lookback).mean()
    return atr


def indicators(df, lookback, drop_atr, hold_bars, trend_len):
    close = df["close"]

    atr = _atr(df, lookback)

    # Máximo de cierre de las últimas `lookback` barras, SIN incluir la barra actual
    # (se usa el cierre previo hacia atrás, por eso se shiftea antes de rolling).
    prior_close = close.shift(1)
    rolling_max_close = prior_close.rolling(lookback, min_periods=lookback).max()
    rolling_min_close = prior_close.rolling(lookback, min_periods=lookback).min()

    # Caída acumulada desde el máximo de cierre reciente hasta el cierre actual.
    drawdown = rolling_max_close - close

    # Umbral de caída en función del ATR.
    drop_threshold = atr * drop_atr

    # Media móvil de tendencia (0 = desactivada).
    if trend_len and trend_len > 0:
        trend_ma = close.rolling(trend_len, min_periods=trend_len).mean()
    else:
        trend_ma = pd.Series(np.nan, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_max_close"] = rolling_max_close
    out["rolling_min_close"] = rolling_min_close
    out["drawdown"] = drawdown
    out["drop_threshold"] = drop_threshold
    out["trend_ma"] = trend_ma
    out["close"] = close

    return out


def generate_signals(df, lookback, drop_atr, hold_bars, trend_len):
    close = df["close"]
    ind = indicators(df, lookback, drop_atr, hold_bars, trend_len)

    rolling_max_close = ind["rolling_max_close"]
    rolling_min_close = ind["rolling_min_close"]
    drawdown = ind["drawdown"]
    drop_threshold = ind["drop_threshold"]
    trend_ma = ind["trend_ma"]

    valid = rolling_max_close.notna() & drop_threshold.notna()

    # Condición de caída acumulada suficiente.
    fell_enough = drawdown > drop_threshold

    # La barra actual deja de hacer mínimos nuevos: cierra por encima del mínimo
    # de cierre reciente (previo a la barra actual).
    stopped_making_lows = close > rolling_min_close

    if trend_len and trend_len > 0:
        trend_ok = close > trend_ma
        trend_ok = trend_ok.fillna(False)
    else:
        trend_ok = pd.Series(True, index=df.index)

    raw_entry = valid & fell_enough & stopped_making_lows & trend_ok
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    target_close = np.nan

    raw_entry_vals = raw_entry.values
    close_vals = close.values
    rolling_max_vals = rolling_max_close.values
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                in_position = True
                bars_in_position = 0
                # Objetivo de recuperación: el máximo de cierre reciente previo a la entrada.
                target_close = rolling_max_vals[i]
                entries_arr[i] = True
        else:
            bars_in_position += 1
            recovered = (not np.isnan(target_close)) and (close_vals[i] >= target_close)
            time_up = bars_in_position >= hold_bars
            if recovered or time_up:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
                target_close = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits