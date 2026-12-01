import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drift_atr": (-1.5, 1.5, "float"),
    "atr_n": (5, 30, "int"),
    "sma_n": (10, 100, "int"),
    "hold_bars": (3, 12, "int"),
}


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, drift_atr, atr_n, sma_n, hold_bars):
    close = df["close"]

    atr = _atr(df, atr_n)
    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    dow = df.index.dayofweek
    is_thursday = pd.Series(dow == 3, index=df.index)

    # último cierre disponible del miércoles, propagado hacia adelante (sin mirar al futuro)
    wed_close_raw = close.where(pd.Series(dow == 2, index=df.index))
    wed_close = wed_close_raw.ffill()

    drift_threshold = wed_close + drift_atr * atr

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["atr"] = atr
    out["sma"] = sma
    out["wed_close"] = wed_close
    out["drift_threshold"] = drift_threshold
    out["is_thursday"] = is_thursday.astype(float)

    return out


def generate_signals(df, drift_atr, atr_n, sma_n, hold_bars):
    ind = indicators(df, drift_atr, atr_n, sma_n, hold_bars)
    close = df["close"]
    dow = df.index.dayofweek

    is_thursday = dow == 3
    below_drift = close < ind["drift_threshold"]
    above_sma = close > ind["sma"]

    valid = ind["wed_close"].notna() & ind["atr"].notna() & ind["sma"].notna()

    entries = pd.Series(
        is_thursday & below_drift.values & above_sma.values & valid.values,
        index=df.index,
    )

    # marcar la última barra de la SEMANA del jueves como entrada (cierre de esa barra 4h)
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_mask = np.zeros(n, dtype=bool)
    for i in entry_idx:
        j = i + hold_bars
        if j < n:
            exit_mask[j] = True

    exits = pd.Series(exit_mask, index=df.index)

    return entries, exits