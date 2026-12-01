import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_corte": (18, 23, "int"),
    "k_rango": (0.5, 2.5, "float"),
    "hold_bars": (2, 12, "int"),
    "n_periodo": (5, 30, "int"),
    "k_obj": (0.5, 3.0, "float"),
}


def indicators(df, hora_corte, k_rango, hold_bars, n_periodo, k_obj):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    bar_return = (close - open_) / open_
    bar_range = (high - low)

    avg_range = bar_range.rolling(window=n_periodo, min_periods=n_periodo).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=n_periodo, min_periods=n_periodo).mean()

    is_cutoff_bar = (df.index.hour == hora_corte).astype(int)
    is_cutoff_bar = pd.Series(is_cutoff_bar, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["atr"] = atr
    out["is_cutoff_bar"] = is_cutoff_bar
    return out


def generate_signals(df, hora_corte, k_rango, hold_bars, n_periodo, k_obj):
    ind = indicators(df, hora_corte, k_rango, hold_bars, n_periodo, k_obj)

    bar_return = ind["bar_return"]
    bar_range = ind["bar_range"]
    avg_range = ind["avg_range"]
    atr = ind["atr"]
    is_cutoff_bar = ind["is_cutoff_bar"].astype(bool)

    condicion_descuento = bar_return < 0
    condicion_libro_fino = bar_range <= (k_rango * avg_range)

    entries = is_cutoff_bar & condicion_descuento & condicion_libro_fino & avg_range.notna()
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)
    close = df["close"].to_numpy()
    atr_vals = atr.to_numpy()

    for i in entry_idx:
        entry_price = close[i]
        objetivo = entry_price + k_obj * atr_vals[i] if not np.isnan(atr_vals[i]) else np.nan
        limite = min(i + hold_bars, n - 1)

        salida_idx = limite
        if not np.isnan(objetivo):
            for j in range(i + 1, limite + 1):
                if close[j] >= objetivo:
                    salida_idx = j
                    break

        exits.iloc[salida_idx] = True

    return entries, exits