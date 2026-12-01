import pandas as pd
import numpy as np

PARAM_SPACE = {
    "liq_pct": (10.0, 40.0, "float"),
    "drop_mult": (0.5, 2.5, "float"),
    "bb_len": (10, 40, "int"),
    "bb_k": (1.5, 3.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, liq_pct, drop_mult, bb_len, bb_k, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Percentil de actividad de tics de la barra dentro de las ultimas 500 barras
    tick_rank = volume.rolling(500, min_periods=50).rank(pct=True) * 100.0

    # ATR simple sobre high-low-close (usando atr_len fijo derivado de bb_len para no
    # añadir un sexto parámetro; se mantiene sensible pero acotado)
    atr_len = 14
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    bar_return = close - close.shift(1)
    norm_return = bar_return / atr.replace(0, np.nan)

    bb_mid = close.rolling(bb_len, min_periods=bb_len).mean()
    bb_std = close.rolling(bb_len, min_periods=bb_len).std()
    bb_lower = bb_mid - bb_k * bb_std
    bb_upper = bb_mid + bb_k * bb_std

    out = pd.DataFrame(index=df.index)
    out["tick_rank"] = tick_rank
    out["atr"] = atr
    out["norm_return"] = norm_return
    out["bb_mid"] = bb_mid
    out["bb_lower"] = bb_lower
    out["bb_upper"] = bb_upper
    return out


def generate_signals(df, liq_pct, drop_mult, bb_len, bb_k, hold_max):
    ind = indicators(df, liq_pct, drop_mult, bb_len, bb_k, hold_max)
    close = df["close"]

    thin_book = ind["tick_rank"] < liq_pct
    abnormal_drop = ind["norm_return"] < -drop_mult
    below_band = close < ind["bb_lower"]

    entries = (thin_book & abnormal_drop & below_band).fillna(False)

    back_above_mid = close > ind["bb_mid"]

    entries_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    back_above_arr = back_above_mid.fillna(False).to_numpy()

    last_exit_covered = -1
    for pos in entries_idx:
        if pos <= last_exit_covered:
            continue
        limit = min(pos + hold_max, n - 1)
        exit_pos = limit
        for j in range(pos + 1, limit + 1):
            if back_above_arr[j]:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True
        last_exit_covered = exit_pos

    return entries, exits