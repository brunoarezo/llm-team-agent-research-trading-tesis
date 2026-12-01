import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_ma": (20, 100, "int"),        # ventana de la media que define la tendencia primaria
    "pullback_n": (5, 40, "int"),        # ventana para el máximo reciente (referencia de retroceso/objetivo)
    "pullback_atr": (0.3, 2.5, "float"), # profundidad mínima del retroceso, en múltiplos de ATR
    "squeeze_q": (0.4, 1.0, "float"),    # fracción de la mediana de ATR que define "contracción"
    "hold_max": (5, 60, "int"),          # barras máximas en la posición
}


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


def indicators(df, trend_ma, pullback_n, pullback_atr, squeeze_q, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Tendencia primaria: media simple causal
    sma_trend = close.rolling(trend_ma).mean()

    # ATR(14) causal (promedio simple del rango verdadero, sin datos futuros)
    tr = _true_range(high, low, close)
    atr14 = tr.rolling(14).mean()

    # Mediana móvil de ATR sobre las últimas 100 barras (referencia de volumen de volatilidad)
    atr_median100 = atr14.rolling(100).median()
    squeeze_ratio = atr14 / atr_median100

    # Máximo de las pullback_n barras PREVIAS a la barra actual (no incluye la barra actual)
    pullback_high_ref = high.rolling(pullback_n).max().shift(1)

    # Distancia del cierre al máximo previo, en múltiplos de ATR (mide la profundidad del retroceso)
    retracement_atr = (pullback_high_ref - close) / atr14

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "atr14": atr14,
            "atr_median100": atr_median100,
            "squeeze_ratio": squeeze_ratio,
            "pullback_high_ref": pullback_high_ref,
            "retracement_atr": retracement_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_ma, pullback_n, pullback_atr, squeeze_q, hold_max):
    close = df["close"]
    ind = indicators(df, trend_ma, pullback_n, pullback_atr, squeeze_q, hold_max)

    sma_trend = ind["sma_trend"]
    atr14 = ind["atr14"]
    atr_median100 = ind["atr_median100"]
    pullback_high_ref = ind["pullback_high_ref"]

    cond_trend_up = close > sma_trend
    cond_pullback = close < (pullback_high_ref - pullback_atr * atr14)
    cond_squeeze = atr14 < (squeeze_q * atr_median100)
    cond_first_bounce = close > close.shift(1)

    raw_entries = (cond_trend_up & cond_pullback & cond_squeeze & cond_first_bounce).fillna(False)

    n = len(df)
    close_arr = close.to_numpy()
    sma_arr = sma_trend.to_numpy()
    target_arr = pullback_high_ref.to_numpy()
    raw_entries_arr = raw_entries.to_numpy()

    entries_final = np.zeros(n, dtype=bool)
    exits_final = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    target_level = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            price = close_arr[i]

            hit_target = (not np.isnan(target_level)) and (price > target_level)
            hit_hold = bars_held >= hold_max
            hit_invalid = (not np.isnan(sma_arr[i])) and (price < sma_arr[i])

            if hit_target or hit_hold or hit_invalid:
                exits_final[i] = True
                in_position = False
                target_level = np.nan
                bars_held = 0
        else:
            if raw_entries_arr[i]:
                in_position = True
                bars_held = 0
                target_level = target_arr[i]
                entries_final[i] = True

    entries = pd.Series(entries_final, index=df.index)
    exits = pd.Series(exits_final, index=df.index)
    return entries, exits