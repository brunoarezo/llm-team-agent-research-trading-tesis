import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (5, 40, "int"),        # longitud del canal (barras) usado para el rango alto/bajo
    "f": (0.05, 1.0, "float"),  # fracción del rango_k que define la profundidad del retroceso exigido
    "m": (3, 20, "int"),        # periodo de la media corta (la media larga es 4*m)
    "hold_max": (5, 60, "int"), # barras máximas que se mantiene abierta la posición
}


def indicators(df, k, f, m, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Rango de las k barras previas a la barra actual (shift(1) evita usar la barra en curso).
    low_min_k = low.rolling(k, min_periods=k).min().shift(1)
    high_max_k = high.rolling(k, min_periods=k).max().shift(1)
    range_k = high_max_k - low_min_k

    # Umbral de entrada: borde bajo del canal + fracción f del rango.
    entry_threshold = low_min_k + f * range_k

    # Filtro estructural de tendencia: media corta vs media larga (4*m), solo con datos pasados.
    sma_m = close.rolling(m, min_periods=m).mean()
    sma_4m = close.rolling(4 * m, min_periods=4 * m).mean()

    out = pd.DataFrame(index=df.index)
    out["low_min_k"] = low_min_k
    out["high_max_k"] = high_max_k
    out["range_k"] = range_k
    out["entry_threshold"] = entry_threshold
    out["sma_m"] = sma_m
    out["sma_4m"] = sma_4m
    out["trend_slope"] = sma_m - sma_4m
    return out


def generate_signals(df, k, f, m, hold_max):
    close = df["close"]
    ind = indicators(df, k, f, m, hold_max)

    price_broke_down = close < ind["entry_threshold"]
    uptrend = ind["sma_m"] > ind["sma_4m"]

    valid = ind["entry_threshold"].notna() & ind["sma_m"].notna() & ind["sma_4m"].notna()

    entries = (price_broke_down & uptrend & valid).fillna(False)

    n = len(df)
    idx = np.arange(n)

    # Máximo de las k barras previas a la entrada, fijado en el momento de cada entrada
    # y propagado hacia adelante de forma causal (ffill solo usa valores pasados).
    entry_high_ref = ind["high_max_k"].where(entries.values)
    entry_high_ref = entry_high_ref.ffill()

    # Barras transcurridas desde la última entrada, también causal (ffill de índices pasados).
    entry_idx_marker = pd.Series(np.where(entries.values, idx, np.nan), index=df.index)
    last_entry_idx = entry_idx_marker.ffill()
    bars_since_entry = pd.Series(idx, index=df.index) - last_entry_idx

    had_entry = last_entry_idx.notna()

    exit_by_recovery = had_entry & entry_high_ref.notna() & (close > entry_high_ref)
    exit_by_time = had_entry & bars_since_entry.notna() & (bars_since_entry >= hold_max)

    exits = (exit_by_recovery | exit_by_time).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits