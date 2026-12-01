import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 25, "int"),
    "lookback": (30, 150, "int"),
    "pct_bajo": (10.0, 40.0, "float"),
    "ma_len": (30, 150, "int"),
    "hold_bars": (3, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, lookback, pct_bajo, ma_len, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Percentil móvil del ATR sobre las últimas 'lookback' barras (solo pasado + actual)
    atr_pct_rank = atr.rolling(lookback, min_periods=lookback).apply(
        lambda x: (x < x[-1]).sum() / (len(x) - 1) * 100.0 if len(x) > 1 else np.nan,
        raw=True,
    )

    ma = df["close"].rolling(ma_len, min_periods=ma_len).mean()

    # Máximo de las 'atr_n' barras previas a la barra actual (excluye la actual)
    prior_high = df["high"].shift(1).rolling(atr_n, min_periods=atr_n).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    out["ma"] = ma
    out["prior_high"] = prior_high
    out["close"] = df["close"]
    return out


def generate_signals(df, atr_n, lookback, pct_bajo, ma_len, hold_bars):
    ind = indicators(df, atr_n, lookback, pct_bajo, ma_len, hold_bars)

    compresion = ind["atr_pct_rank"] < pct_bajo
    retroceso = df["close"] < df["close"].shift(1)
    tendencia_alcista = df["close"] > ind["ma"]

    entries = (compresion & retroceso & tendencia_alcista).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    prior_high_vals = ind["prior_high"].to_numpy()

    for i in entry_idx:
        target_high = prior_high_vals[i]
        exit_pos = None
        max_pos = min(i + hold_bars, n - 1)
        for j in range(i + 1, max_pos + 1):
            if not np.isnan(target_high) and close_vals[j] > target_high:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = max_pos
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits