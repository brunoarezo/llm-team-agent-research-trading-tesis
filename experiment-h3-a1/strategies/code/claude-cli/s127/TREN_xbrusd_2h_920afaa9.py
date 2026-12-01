import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 20, "int"),
    "ma_slow": (20, 60, "int"),
    "pull_min": (0.0, 1.5, "float"),
    "pull_max": (1.0, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_fast, ma_slow, pull_min, pull_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast_ma = close.rolling(ma_fast).mean()
    slow_ma = close.rolling(ma_slow).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20).mean()

    # Máximo de las 20 barras previas (excluye la barra actual: sin fuga de futuro)
    highest_high_20 = high.shift(1).rolling(20).max()

    # Retroceso en unidades de ATR(20) por debajo de ese máximo previo
    pullback_atr = (highest_high_20 - close) / atr20

    out = pd.DataFrame(
        {
            "fast_ma": fast_ma,
            "slow_ma": slow_ma,
            "atr20": atr20,
            "highest_high_20": highest_high_20,
            "pullback_atr": pullback_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_fast, ma_slow, pull_min, pull_max, hold_max):
    ind = indicators(df, ma_fast, ma_slow, pull_min, pull_max, hold_max)
    close = df["close"]

    trend_up = ind["fast_ma"] > ind["slow_ma"]
    pullback_ok = (ind["pullback_atr"] >= pull_min) & (ind["pullback_atr"] <= pull_max)
    bullish_resume = close > close.shift(1)

    entries = (trend_up & pullback_ok & bullish_resume).fillna(False)

    # Salida por objetivo de reanudación: cierre supera el máximo previo de 20 barras
    target_break = close > ind["highest_high_20"]
    # Salida por ruptura de tendencia: cierre pierde la media lenta
    trend_break = close < ind["slow_ma"]

    n = len(df)
    idx_arr = np.arange(n)
    entry_pos = np.where(entries.values, idx_arr, np.nan)
    last_entry_pos = pd.Series(entry_pos, index=df.index).ffill()
    bars_since_entry = idx_arr - last_entry_pos.values
    hold_exceeded = pd.Series(bars_since_entry >= hold_max, index=df.index) & last_entry_pos.notna()

    exits = (target_break.fillna(False) | trend_break.fillna(False) | hold_exceeded)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits