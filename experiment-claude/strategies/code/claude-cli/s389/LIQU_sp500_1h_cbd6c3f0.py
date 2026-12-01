import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_cierre": (0.1, 0.5, "float"),
    "factor_rango": (1.0, 2.5, "float"),
    "n_rango": (5, 30, "int"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, umbral_cierre, factor_rango, n_rango, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rng = high - low
    rng_safe = rng.replace(0, np.nan)

    close_pos = (close - low) / rng_safe

    ret_close = close.pct_change()

    median_rng = rng.rolling(window=n_rango, min_periods=n_rango).median()

    is_thu_fri = pd.Series(df.index.dayofweek, index=df.index).isin([3, 4])

    out = pd.DataFrame(index=df.index)
    out["rango"] = rng
    out["close_pos"] = close_pos
    out["ret_close"] = ret_close
    out["median_rng"] = median_rng
    out["rng_ratio"] = rng / median_rng
    out["is_thu_fri"] = is_thu_fri.astype(float)

    return out


def generate_signals(df, umbral_cierre, factor_rango, n_rango, hold_bars):
    ind = indicators(df, umbral_cierre, factor_rango, n_rango, hold_bars)

    cond_dia = ind["is_thu_fri"] == 1.0
    cond_bajista = ind["ret_close"] < 0
    cond_cierre_bajo = ind["close_pos"] < umbral_cierre
    cond_rango_amplio = ind["rng_ratio"] > factor_rango

    senal = cond_dia & cond_bajista & cond_cierre_bajo & cond_rango_amplio
    senal = senal.fillna(False)

    entries = senal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    high_vals = df["high"].values

    for idx in entry_idx:
        signal_bar_idx = idx - 1
        if signal_bar_idx < 0:
            continue
        signal_high = high_vals[signal_bar_idx]

        exit_idx = None
        limite = min(idx + hold_bars, n - 1)
        for j in range(idx + 1, limite + 1):
            if high_vals[j] > signal_high:
                exit_idx = j
                break
        if exit_idx is None:
            exit_idx = limite

        exits.iloc[exit_idx] = True

    return entries, exits