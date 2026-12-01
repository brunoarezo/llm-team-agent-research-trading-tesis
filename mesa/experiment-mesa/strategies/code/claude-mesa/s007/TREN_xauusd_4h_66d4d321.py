import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_lo": (0.03, 0.22, "float"),
    "n_flow": (4, 14, "int"),
    "stop_atr": (0.7, 2.2, "float"),
    "tp_r": (1.1, 2.6, "float"),
}

HOLD_BARS = 8  # constante, no sometida a la grilla


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    return atr


def indicators(df, gap_lo, n_flow, stop_atr, tp_r):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    up = (close > open_).astype(float)
    up_vol = volume.where(close > open_, 0.0)

    vol_sum = volume.rolling(n_flow, min_periods=n_flow).sum()
    up_vol_sum = up_vol.rolling(n_flow, min_periods=n_flow).sum()

    vshare = up_vol_sum / vol_sum
    bshare = up.rolling(n_flow, min_periods=n_flow).mean()
    gap = vshare - bshare

    sma90 = close.rolling(90, min_periods=90).mean()
    atr14 = _atr(df, 14)

    out = pd.DataFrame(index=df.index)
    out["vshare"] = vshare
    out["bshare"] = bshare
    out["gap"] = gap
    out["sma90"] = sma90
    out["atr14"] = atr14
    out["gap_lo"] = gap_lo
    out["stop_atr"] = stop_atr
    out["tp_r"] = tp_r
    return out


def generate_signals(df, gap_lo, n_flow, stop_atr, tp_r):
    close = df["close"]
    ind = indicators(df, gap_lo, n_flow, stop_atr, tp_r)
    gap = ind["gap"]
    sma90 = ind["sma90"]
    atr14 = ind["atr14"]

    is_20h = df.index.hour == 20

    raw_signal = (gap >= gap_lo) & (close > sma90) & atr14.notna() & gap.notna()
    raw_signal = raw_signal & (~is_20h)  # descarta señal impresa a las 20:00

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    stop_price = np.nan
    tp_price = np.nan
    bars_held = 0
    pending_entry_idx = None

    for i in range(n):
        # Procesar entrada pendiente (ejecutada al open de la barra actual)
        if pending_entry_idx is not None and not in_position:
            entry_price = df["open"].iloc[i]
            atr_val = atr14.iloc[pending_entry_idx]
            stop_price = entry_price - stop_atr * atr_val
            risk = entry_price - stop_price
            tp_price = entry_price + tp_r * risk
            in_position = True
            bars_held = 0
            entries.iloc[i] = True
            pending_entry_idx = None

        elif in_position:
            bars_held += 1
            high = df["high"].iloc[i]
            low = df["low"].iloc[i]

            hit_stop = low <= stop_price
            hit_tp = high >= tp_price
            expired = bars_held >= HOLD_BARS

            if hit_stop or hit_tp or expired:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan
                tp_price = np.nan
                bars_held = 0
                continue

        # Generar nueva señal pendiente de entrada (si no hay posición abierta)
        if not in_position and pending_entry_idx is None:
            if raw_signal.iloc[i] and i + 1 < n:
                pending_entry_idx = i

    return entries, exits