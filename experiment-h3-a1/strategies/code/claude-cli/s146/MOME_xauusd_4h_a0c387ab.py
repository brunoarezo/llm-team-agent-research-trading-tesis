import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (5, 30, "int"),
    "tend_n": (30, 150, "int"),
    "sal_n": (5, 40, "int"),
    "hold_max": (10, 80, "int"),
    "comp_pct": (5.0, 40.0, "float"),
}


def indicators(df, comp_n, tend_n, sal_n, hold_max, comp_pct):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Volatilidad reciente vs su propio historial (compresión de rango)
    atr_comp = true_range.rolling(comp_n).mean()
    atr_threshold = atr_comp.rolling(250).quantile(comp_pct / 100.0)

    # Máximo de las comp_n barras previas (excluye la barra actual)
    prior_high_max = high.shift(1).rolling(comp_n).max()

    # Filtros de tendencia y de salida
    tend_ma = close.rolling(tend_n).mean()
    sal_ma = close.rolling(sal_n).mean()

    compression = (atr_comp < atr_threshold).astype(float)
    breakout = (close > prior_high_max).astype(float)
    trend_ok = (close > tend_ma).astype(float)
    raw_entry = ((compression > 0) & (breakout > 0) & (trend_ok > 0)).astype(float)
    raw_exit = (close < sal_ma).astype(float)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_comp"] = atr_comp
    out["atr_threshold"] = atr_threshold
    out["prior_high_max"] = prior_high_max
    out["tend_ma"] = tend_ma
    out["sal_ma"] = sal_ma
    out["compression"] = compression
    out["breakout"] = breakout
    out["trend_ok"] = trend_ok
    out["raw_entry"] = raw_entry
    out["raw_exit"] = raw_exit
    return out


def generate_signals(df, comp_n, tend_n, sal_n, hold_max, comp_pct):
    ind = indicators(df, comp_n, tend_n, sal_n, hold_max, comp_pct)
    raw_entry = ind["raw_entry"] > 0
    raw_exit = ind["raw_exit"] > 0

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    raw_entry_vals = raw_entry.to_numpy()
    raw_exit_vals = raw_exit.to_numpy()
    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries_vals[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if raw_exit_vals[i] or bars_held >= hold_max:
                exits_vals[i] = True
                in_position = False

    entries[:] = entries_vals
    exits[:] = exits_vals
    return entries, exits