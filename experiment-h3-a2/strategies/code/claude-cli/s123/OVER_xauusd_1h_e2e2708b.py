import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 22, "int"),
    "diurnal_bars": (4, 10, "int"),
    "atr_n": (7, 30, "int"),
    "min_move": (0.1, 1.5, "float"),
    "hold_bars": (6, 16, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, hora_cierre, diurnal_bars, atr_n, min_move, hold_bars):
    close = df["close"]

    is_close_bar = pd.Series(df.index.hour == hora_cierre, index=df.index)

    diurnal_return = close - close.shift(diurnal_bars)
    diurnal_return_pct = diurnal_return / close.shift(diurnal_bars)

    atr = _atr(df, atr_n)

    threshold = min_move * atr

    out = pd.DataFrame(index=df.index)
    out["is_close_bar"] = is_close_bar.astype(float)
    out["diurnal_return"] = diurnal_return
    out["diurnal_return_pct"] = diurnal_return_pct
    out["atr"] = atr
    out["threshold"] = threshold
    out["move_exceeds_threshold"] = (diurnal_return.abs() > threshold).astype(float)
    return out


def generate_signals(df, hora_cierre, diurnal_bars, atr_n, min_move, hold_bars):
    close = df["close"]

    is_close_bar = pd.Series(df.index.hour == hora_cierre, index=df.index)

    diurnal_return = close - close.shift(diurnal_bars)

    atr = _atr(df, atr_n)
    threshold = min_move * atr

    valid = diurnal_return.notna() & atr.notna()

    condition = (
        is_close_bar
        & valid
        & (diurnal_return < 0)
        & (diurnal_return.abs() > threshold)
    )

    entries = condition.fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_idx + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits