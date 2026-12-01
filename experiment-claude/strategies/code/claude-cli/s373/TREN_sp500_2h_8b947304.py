import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (80, 250, "int"),
    "ma_corto": (10, 40, "int"),
    "rsi_n": (5, 25, "int"),
    "rsi_umbral": (30.0, 55.0, "float"),
    "atr_target": (0.5, 3.0, "float"),
}


def _sma(series, n):
    return series.rolling(n).mean()


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def _atr(df, n=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()


def indicators(df, ma_largo, ma_corto, rsi_n, rsi_umbral, atr_target):
    close = df["close"]

    sma_largo = _sma(close, ma_largo)
    sma_corto = _sma(close, ma_corto)
    sma_largo_prev20 = sma_largo.shift(20)
    rsi = _rsi(close, rsi_n)
    atr14 = _atr(df, 14)

    target_level = sma_corto + atr_target * atr14

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["sma_largo_prev20"] = sma_largo_prev20
    out["rsi"] = rsi
    out["atr14"] = atr14
    out["target_level"] = target_level
    out["trend_up"] = (close > sma_largo) & (sma_largo > sma_largo_prev20)
    out["pullback"] = (rsi < rsi_umbral) | (close < sma_corto)
    return out


def generate_signals(df, ma_largo, ma_corto, rsi_n, rsi_umbral, atr_target):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, ma_largo, ma_corto, rsi_n, rsi_umbral, atr_target)

    trend_up_prev = ind["trend_up"].shift(1).fillna(False).astype(bool)
    pullback_prev = ind["pullback"].shift(1).fillna(False).astype(bool)
    sma_largo_prev = ind["sma_largo"].shift(1)
    target_level_prev = ind["target_level"].shift(1)

    turn_confirm = close > open_

    entries = trend_up_prev & pullback_prev & turn_confirm
    entries = entries.fillna(False).astype(bool)

    target_hit = close > target_level_prev
    trend_broken = close < sma_largo_prev

    exits = target_hit | trend_broken
    exits = exits.fillna(False).astype(bool)

    entries = entries & entries.index.notna()

    hold_max = ma_corto * 3

    in_position = False
    bars_held = 0
    exits_final = np.zeros(len(df), dtype=bool)
    entries_arr = entries.to_numpy()
    exits_arr = exits.to_numpy()

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exits_arr[i] or bars_held >= hold_max:
                exits_final[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_final, index=df.index)

    return entries, exits