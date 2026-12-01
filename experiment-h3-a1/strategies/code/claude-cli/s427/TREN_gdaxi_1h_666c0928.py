import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_fast": (10, 40, "int"),
    "ema_slow": (100, 250, "int"),
    "pullback_atr": (0.5, 2.0, "float"),
    "hold_bars": (6, 36, "int"),
}


def indicators(df, ema_fast, ema_slow, pullback_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(ema_fast).mean()
    sma_slow = close.rolling(ema_slow).mean()
    sma_slow_prev = sma_slow.shift(max(int(ema_slow / 4), 1))

    prev_tr1 = high - low
    prev_tr2 = (high - close.shift(1)).abs()
    prev_tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([prev_tr1, prev_tr2, prev_tr3], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    rolling_high_fast = high.rolling(ema_fast).max()

    uptrend = (close > sma_slow) & (sma_slow > sma_slow_prev)
    pullback_touch = low <= sma_fast
    pullback_depth = (rolling_high_fast - close) >= (pullback_atr * atr)

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["sma_slow_prev"] = sma_slow_prev
    out["atr"] = atr
    out["rolling_high_fast"] = rolling_high_fast
    out["uptrend"] = uptrend.astype(float)
    out["pullback_touch"] = pullback_touch.astype(float)
    out["pullback_depth"] = pullback_depth.astype(float)
    return out


def generate_signals(df, ema_fast, ema_slow, pullback_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(ema_fast).mean()
    sma_slow = close.rolling(ema_slow).mean()
    shift_n = max(int(ema_slow / 4), 1)
    sma_slow_prev = sma_slow.shift(shift_n)

    prev_tr1 = high - low
    prev_tr2 = (high - close.shift(1)).abs()
    prev_tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([prev_tr1, prev_tr2, prev_tr3], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    rolling_high_fast = high.rolling(ema_fast).max()

    uptrend = (close > sma_slow) & (sma_slow > sma_slow_prev)
    pullback_touch = low <= sma_fast
    pullback_depth = (rolling_high_fast - close) >= (pullback_atr * atr)

    setup = uptrend & pullback_touch & pullback_depth
    setup = setup.fillna(False)

    # Entrada en la barra siguiente al cumplirse las condiciones (datos cerrados)
    entries = setup.shift(1).fillna(False).astype(bool)

    # Nivel de estructura a reclamar: el máximo previo a la entrada, calculado
    # en el momento del setup y arrastrado una barra junto con la entrada.
    structure_level = rolling_high_fast.shift(1)

    valid = entries & structure_level.notna() & sma_slow.notna()
    entries = valid

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    sma_slow_vals = sma_slow.to_numpy()
    structure_vals = structure_level.to_numpy()

    for i in entry_idx:
        exit_pos = None
        limit = min(i + hold_bars, n - 1)
        for j in range(i + 1, n):
            c = close_vals[j]
            cond_reclaim = c > structure_vals[i]
            cond_broken = (not np.isnan(sma_slow_vals[j])) and (c < sma_slow_vals[j])
            if cond_reclaim or cond_broken:
                exit_pos = j
                break
            if j >= limit:
                exit_pos = j
                break
        if exit_pos is not None:
            exits.iloc[exit_pos] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits