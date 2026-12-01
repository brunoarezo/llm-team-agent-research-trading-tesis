import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.1, 2.5, "float"),
    "cierre_pos": (0.45, 0.8, "float"),
    "tendencia_n": (10, 60, "int"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, atr_n, exp_mult, cierre_pos, tendencia_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)

    rango = (high - low).replace(0, np.nan)
    cierre_en_barra = (close - low) / rango

    tendencia = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    expansion_ratio = tr / atr
    bajista = (close < open_).astype(float)
    sobre_tendencia = (close > tendencia).astype(float)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["expansion_ratio"] = expansion_ratio
    out["cierre_en_barra"] = cierre_en_barra
    out["tendencia"] = tendencia
    out["bajista"] = bajista
    out["sobre_tendencia"] = sobre_tendencia
    return out


def generate_signals(df, atr_n, exp_mult, cierre_pos, tendencia_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, atr_n, exp_mult, cierre_pos, tendencia_n, hold_bars)

    expansion = ind["tr"] > (exp_mult * ind["atr"])
    fue_bajista = close < open_
    cierre_alto = ind["cierre_en_barra"] > cierre_pos
    sobre_tendencia = close > ind["tendencia"]

    entries = expansion & fue_bajista & cierre_alto & sobre_tendencia
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = high.to_numpy()
    close_vals = close.to_numpy()

    for i in entry_idx:
        entry_high = high_vals[i]
        limite = min(i + hold_bars, n - 1)
        salida_idx = limite
        for j in range(i + 1, limite + 1):
            if close_vals[j] > entry_high:
                salida_idx = j
                break
        exits.iloc[salida_idx] = True

    return entries, exits