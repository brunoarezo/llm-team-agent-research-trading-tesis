import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 20, "int"),
    "liq_len": (2, 8, "int"),
    "sma_len": (100, 300, "int"),
    "hold_bars": (8, 20, "int"),
    "tp_k": (0.5, 3.0, "float"),
}


def indicators(df, hora_entrada, liq_len, sma_len, hold_bars, tp_k):
    close = df["close"]

    sma = close.rolling(sma_len, min_periods=sma_len).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    close_shift = close.shift(liq_len)
    liq_drop = close - close_shift

    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["dow"] = dow
    out["hour"] = hour
    out["liq_drop"] = liq_drop
    out["atr"] = atr
    return out


def generate_signals(df, hora_entrada, liq_len, sma_len, hold_bars, tp_k):
    close = df["close"]
    ind = indicators(df, hora_entrada, liq_len, sma_len, hold_bars, tp_k)

    sma = ind["sma"]
    dow = ind["dow"]
    hour = ind["hour"]
    liq_drop = ind["liq_drop"]
    atr = ind["atr"]

    sl_k = tp_k * 1.5

    is_friday = dow == 4
    is_late_session = hour >= hora_entrada
    is_liquidation_drop = liq_drop < 0
    not_structural_downtrend = close > sma

    entry_condition = is_friday & is_late_session & is_liquidation_drop & not_structural_downtrend

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entry_condition.values)[0]

    in_position = False
    entry_price = np.nan
    entry_pos = -1

    close_vals = close.values
    atr_vals = atr.values
    entry_cond_vals = entry_condition.values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_pos = i
        else:
            bars_held = i - entry_pos
            price = close_vals[i]
            a = atr_vals[i]

            hit_time = bars_held >= hold_bars
            hit_tp = (not np.isnan(a)) and (price > entry_price + tp_k * a)
            hit_sl = (not np.isnan(a)) and (price < entry_price - sl_k * a)

            if hit_time or hit_tp or hit_sl:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_pos = -1

    return entries, exits