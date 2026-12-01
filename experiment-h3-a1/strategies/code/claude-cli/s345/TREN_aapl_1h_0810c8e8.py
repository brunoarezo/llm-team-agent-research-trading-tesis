import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_high": (5, 30, "int"),
    "d_atr": (0.5, 3.0, "float"),
    "l_trend": (20, 100, "int"),
    "atr_len": (10, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_high, d_atr, l_trend, atr_len, hold_max):
    close = df["close"]
    open_ = df["open"]

    tr = _true_range(df)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    # Máximo de las últimas n_high barras, SIN incluir la barra actual
    # (usa solo información previa a la barra en curso).
    rolling_high_prev = df["high"].shift(1).rolling(window=n_high, min_periods=n_high).max()

    # Desplazamiento normalizado del cierre respecto al máximo reciente,
    # expresado en múltiplos de ATR (rango medio verdadero de atr_len barras).
    displacement_atr = (rolling_high_prev - close) / atr.replace(0, np.nan)

    sma_trend = close.rolling(window=l_trend, min_periods=l_trend).mean()

    bullish_bar = close > open_

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_high_prev"] = rolling_high_prev
    out["displacement_atr"] = displacement_atr
    out["sma_trend"] = sma_trend
    out["bullish_bar"] = bullish_bar.astype(float)
    out["trend_intact"] = (close > sma_trend).astype(float)
    out["pullback_trigger"] = (displacement_atr > d_atr).astype(float)

    return out


def generate_signals(df, n_high, d_atr, l_trend, atr_len, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, n_high, d_atr, l_trend, atr_len, hold_max)

    rolling_high_prev = ind["rolling_high_prev"]
    displacement_atr = ind["displacement_atr"]
    sma_trend = ind["sma_trend"]

    trend_intact = close > sma_trend
    bullish_bar = close > open_
    pullback_trigger = displacement_atr > d_atr

    valid = rolling_high_prev.notna() & displacement_atr.notna() & sma_trend.notna()

    entries_raw = valid & pullback_trigger & trend_intact & bullish_bar

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_level = np.nan

    close_vals = close.values
    trend_vals = sma_trend.values
    entries_raw_vals = entries_raw.values
    rolling_high_vals = rolling_high_prev.values
    n = len(df)

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                target_level = rolling_high_vals[i]
        else:
            bars_held = i - entry_idx
            recovered = (not np.isnan(target_level)) and (close_vals[i] >= target_level)
            trend_broken = (not np.isnan(trend_vals[i])) and (close_vals[i] < trend_vals[i])
            time_out = bars_held >= hold_max

            if recovered or trend_broken or time_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan

    return entries, exits