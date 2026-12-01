import pandas as pd
import numpy as np

PARAM_SPACE = {
    "exp_mult": (1.2, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, exp_mult, atr_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    ret3 = close.pct_change(3)
    rng = high - low
    avg_rng = rng.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ret3"] = ret3
    out["range"] = rng
    out["avg_range"] = avg_rng
    out["range_ratio"] = rng / avg_rng
    out["bar_bullish"] = (close >= open_).astype(int)
    return out


def generate_signals(df, exp_mult, atr_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    ret3 = close.pct_change(3)
    rng = high - low
    avg_rng = rng.rolling(atr_n).mean()
    range_ratio = rng / avg_rng

    # Condiciones evaluadas en la barra t-1 (ya cerrada al momento de decidir en t)
    cond_fall_prev = ret3.shift(1) < 0
    cond_expansion_prev = range_ratio.shift(1) > exp_mult
    # Condicion de la barra t (ya cerrada): cierre >= apertura
    cond_bullish_curr = close >= open_

    entries = cond_fall_prev & cond_expansion_prev & cond_bullish_curr
    entries = entries.fillna(False)

    # Nivel objetivo: maximo de la barra t-1 (referencia fija tomada en el momento de entrada)
    target_level = high.shift(1)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    target_arr = target_level.to_numpy()

    for i in entry_idx:
        limit = min(i + hold_bars, n - 1)
        exit_pos = limit  # salida por tiempo por defecto
        for j in range(i + 1, limit + 1):
            if not np.isnan(target_arr[i]) and close_arr[j] >= target_arr[i]:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits