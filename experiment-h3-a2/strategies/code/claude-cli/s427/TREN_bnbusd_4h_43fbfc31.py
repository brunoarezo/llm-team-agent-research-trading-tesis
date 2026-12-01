import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ch_len": (15, 60, "int"),
    "ma_fast": (5, 35, "int"),
    "ma_slow": (40, 220, "int"),
    "trail_mult": (1.5, 5.0, "float"),
}


def indicators(df, ch_len, ma_fast, ma_slow, trail_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_alto = high.shift(1).rolling(window=ch_len, min_periods=ch_len).max()

    sma_fast = close.rolling(window=ma_fast, min_periods=ma_fast).mean()
    sma_slow = close.rolling(window=ma_slow, min_periods=ma_slow).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    regimen_alcista = (sma_fast > sma_slow).astype(float)

    out = pd.DataFrame(
        {
            "canal_alto": canal_alto,
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "atr": atr,
            "regimen_alcista": regimen_alcista,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ch_len, ma_fast, ma_slow, trail_mult):
    ind = indicators(df, ch_len, ma_fast, ma_slow, trail_mult)

    close = df["close"]
    high = df["high"]

    canal_alto = ind["canal_alto"]
    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    atr = ind["atr"]

    regimen_alcista = sma_fast > sma_slow
    ruptura = close > canal_alto

    raw_entry = ruptura & regimen_alcista & canal_alto.notna() & sma_fast.notna() & sma_slow.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    max_high_since_entry = np.nan

    raw_entry_vals = raw_entry.values
    close_vals = close.values
    high_vals = high.values
    atr_vals = atr.values
    regimen_vals = regimen_alcista.values

    for i in range(n):
        if not in_pos:
            if i > 0 and raw_entry_vals[i - 1]:
                entries.iloc[i] = True
                in_pos = True
                max_high_since_entry = high_vals[i]
        else:
            if high_vals[i] > max_high_since_entry:
                max_high_since_entry = high_vals[i]

            cur_atr = atr_vals[i]
            trail_level = max_high_since_entry - trail_mult * cur_atr if not math.isnan(cur_atr) else np.nan

            trail_hit = (not math.isnan(trail_level)) and (close_vals[i] < trail_level)
            regime_flip = not regimen_vals[i]

            if trail_hit or regime_flip:
                exits.iloc[i] = True
                in_pos = False
                max_high_since_entry = np.nan

    return entries, exits