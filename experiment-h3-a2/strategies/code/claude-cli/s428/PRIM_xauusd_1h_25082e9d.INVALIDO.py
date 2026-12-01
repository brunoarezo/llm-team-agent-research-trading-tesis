import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (12, 48, "int"),
    "flush_atr": (0.8, 2.5, "float"),
    "vol_ratio_max": (0.5, 0.95, "float"),
    "regime_window": (100, 300, "int"),
    "hold_max": (4, 12, "int"),
}


def indicators(df, atr_window, flush_atr, vol_ratio_max, regime_window, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR medido hasta t-1: se calcula sobre TR y se desplaza una barra
    atr = tr.rolling(atr_window, min_periods=atr_window).mean().shift(1)

    # mediana de volumen de las ultimas 120 barras, sin incluir la barra actual
    vol_median = volume.rolling(120, min_periods=20).median().shift(1)

    sma_regime = close.rolling(regime_window, min_periods=regime_window).mean()

    drop = prev_close - close
    flush_threshold = flush_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["drop"] = drop
    out["flush_threshold"] = flush_threshold
    out["vol_median"] = vol_median
    out["vol_ratio"] = volume / vol_median
    out["sma_regime"] = sma_regime
    out["prev_close"] = prev_close
    return out


def generate_signals(df, atr_window, flush_atr, vol_ratio_max, regime_window, hold_max):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, atr_window, flush_atr, vol_ratio_max, regime_window, hold_max)

    flush_cond = ind["drop"] > ind["flush_threshold"]
    thin_book_cond = volume < (vol_ratio_max * ind["vol_median"])
    regime_cond = close > ind["sma_regime"]

    valid = ind["atr"].notna() & ind["vol_median"].notna() & ind["sma_regime"].notna()

    entries = flush_cond & thin_book_cond & regime_cond & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    prev_close_vals = ind["prev_close"].to_numpy()

    for i in entry_idx:
        target_level = prev_close_vals[i]
        if np.isnan(target_level):
            continue
        last = min(i + hold_max, n - 1)
        exit_pos = last  # salida por tiempo por defecto
        for j in range(i + 1, last + 1):
            if close_vals[j] >= target_level:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits