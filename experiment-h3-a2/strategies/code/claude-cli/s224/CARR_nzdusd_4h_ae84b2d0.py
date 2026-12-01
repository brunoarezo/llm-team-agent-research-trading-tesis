import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 100, "int"),
    "pullback_n": (5, 40, "int"),
    "atr_mult": (0.5, 3.0, "float"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, trend_n, pullback_n, atr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Estructura lenta: SMA de cierre
    sma_trend = close.rolling(trend_n).mean()

    # ATR(14) fijo, tal como especifica la idea
    atr_period = 14
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = true_range.rolling(atr_period).mean()

    # Máximo de high y mínimo de low en la ventana de pullback_n barras,
    # ambos inclusivos de la barra actual (solo datos pasados/presentes)
    rolling_max_high = high.rolling(pullback_n).max()
    rolling_min_low = low.rolling(pullback_n).min()

    # Retroceso somero: distancia desde el máximo reciente hasta el cierre
    pullback_depth = rolling_max_high - close

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr14"] = atr14
    out["rolling_max_high"] = rolling_max_high
    out["rolling_min_low"] = rolling_min_low
    out["pullback_depth"] = pullback_depth
    out["pullback_threshold"] = atr_mult * atr14
    return out


def generate_signals(df, trend_n, pullback_n, atr_mult, hold_bars):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, trend_n, pullback_n, atr_mult, hold_bars)
    sma_trend = ind["sma_trend"]
    rolling_min_low = ind["rolling_min_low"]
    pullback_depth = ind["pullback_depth"]
    pullback_threshold = ind["pullback_threshold"]

    cond_trend = close > sma_trend
    cond_shallow = pullback_depth < pullback_threshold
    cond_bullish_bar = close > open_

    signal = cond_trend & cond_shallow & cond_bullish_bar
    signal = signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_arr = close.to_numpy()
    sma_arr = sma_trend.to_numpy()
    min_low_arr = rolling_min_low.to_numpy()
    signal_arr = signal.to_numpy()

    in_position = False
    pending_entry = False
    pending_signal_idx = -1
    bars_in_position = 0
    stop_level = -np.inf

    for i in range(n):
        # Materializar entrada pendiente de la barra anterior (la señal
        # cierra en pending_signal_idx, la entrada ocurre en la barra i)
        if pending_entry and not in_position:
            entries.iloc[i] = True
            in_position = True
            bars_in_position = 0
            stop_ref = min_low_arr[pending_signal_idx]
            stop_level = stop_ref if not np.isnan(stop_ref) else -np.inf
            pending_entry = False

        if in_position:
            bars_in_position += 1
            exit_now = False

            if bars_in_position >= hold_bars:
                exit_now = True
            elif not np.isnan(sma_arr[i]) and close_arr[i] < sma_arr[i]:
                exit_now = True
            elif close_arr[i] < stop_level:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False

        if not in_position and not pending_entry:
            if signal_arr[i]:
                pending_entry = True
                pending_signal_idx = i

    return entries, exits