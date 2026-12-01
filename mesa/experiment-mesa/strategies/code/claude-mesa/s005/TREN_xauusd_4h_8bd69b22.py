import pandas as pd
import numpy as np

PARAM_SPACE = {
    "imp_atr": (3.0, 6.0, "float"),
    "trend_len": (100, 200, "int"),
    "target_atr": (2.5, 3.5, "float"),
    "hold_max": (14, 24, "int"),
}

_ATR_LEN = 20
_KS = (4, 6, 9, 13)


def _atr_wilder(high, low, close, length):
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    return atr


def _prep(df):
    # Trabajar solo sobre barras con hora de broker distinta de 00:00
    mask = df.index.hour != 0
    sub = df.loc[mask]
    return sub


def indicators(df, imp_atr, trend_len, target_atr, hold_max):
    sub = _prep(df)

    close = sub["close"]
    high = sub["high"]
    low = sub["low"]

    atr = _atr_wilder(high, low, close, _ATR_LEN)
    atr_prev = atr.shift(1)

    sma = close.rolling(trend_len, min_periods=trend_len).mean()
    sma_prev10 = sma.shift(10)

    impulse_max = pd.Series(np.nan, index=sub.index)
    for k in _KS:
        atr_prev_k = atr.shift(k)
        delta = close - close.shift(k)
        ratio = delta / atr_prev_k.replace(0, np.nan)
        impulse_max = impulse_max.combine(ratio, func=lambda a, b: np.nanmax([a, b]) if not (np.isnan(a) and np.isnan(b)) else np.nan)

    out = pd.DataFrame({
        "atr": atr,
        "atr_prev": atr_prev,
        "sma_trend": sma,
        "sma_trend_prev10": sma_prev10,
        "impulse_ratio_max": impulse_max,
    }, index=sub.index)

    out = out.reindex(df.index)
    return out


def generate_signals(df, imp_atr, trend_len, target_atr, hold_max):
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sub = _prep(df)
    if len(sub) == 0:
        return entries, exits

    close = sub["close"]
    high = sub["high"]
    low = sub["low"]

    atr = _atr_wilder(high, low, close, _ATR_LEN)
    sma = close.rolling(trend_len, min_periods=trend_len).mean()
    sma_prev10 = sma.shift(10)

    # Impulso: para cada k, condicion individual, luego OR entre las 4 ventanas
    impulse_ok = pd.Series(False, index=sub.index)
    for k in _KS:
        atr_prev_k = atr.shift(k)
        delta = close - close.shift(k)
        cond_k = (delta >= imp_atr * atr_prev_k) & atr_prev_k.notna()
        impulse_ok = impulse_ok | cond_k.fillna(False)

    trend_ok = (close > sma) & (sma > sma_prev10)
    trend_ok = trend_ok.fillna(False)

    entry_cond_sub = (impulse_ok & trend_ok).fillna(False)

    # Simular ejecucion secuencial: una sola posicion abierta a la vez
    sub_idx = sub.index
    n = len(sub_idx)
    entry_arr = np.zeros(n, dtype=bool)
    exit_arr = np.zeros(n, dtype=bool)

    close_vals = close.values
    atr_vals = atr.values
    entry_cond_vals = entry_cond_sub.values

    in_position = False
    entry_close = np.nan
    A = np.nan
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entry_arr[i] = True
                in_position = True
                entry_close = close_vals[i]
                A = atr_vals[i]
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            c = close_vals[i]
            hit_target = (not np.isnan(A)) and (c >= entry_close + target_atr * A)
            hit_stop = (not np.isnan(A)) and (c <= entry_close - 1.5 * A)
            hit_time = bars_in_pos >= hold_max
            if hit_target or hit_stop or hit_time:
                exit_arr[i] = True
                in_position = False
                entry_close = np.nan
                A = np.nan
                bars_in_pos = 0

    entries_sub = pd.Series(entry_arr, index=sub_idx)
    exits_sub = pd.Series(exit_arr, index=sub_idx)

    entries.loc[entries_sub.index] = entries_sub
    exits.loc[exits_sub.index] = exits_sub

    return entries, exits