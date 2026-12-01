import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "k_atr": (1.0, 3.0, "float"),
    "range_atr_th": (0.8, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_ma, atr_n, k_atr, range_atr_th, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    ma = close.rolling(n_ma).mean()
    lower_band = ma - k_atr * atr

    bar_range = high - low
    safe_range = bar_range.where(bar_range > 0, np.nan)
    close_pos = (close - low) / safe_range
    close_pos = close_pos.fillna(0.5)

    bar_range_atr = bar_range / atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "ma": ma,
            "lower_band": lower_band,
            "close_pos": close_pos,
            "bar_range_atr": bar_range_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ma, atr_n, k_atr, range_atr_th, hold_max):
    ind = indicators(df, n_ma, atr_n, k_atr, range_atr_th, hold_max)
    close = df["close"]

    panic_condition = (
        (close < ind["lower_band"])
        & (ind["close_pos"] < 0.33)
        & (ind["bar_range_atr"] > range_atr_th)
    )
    panic_condition = panic_condition.fillna(False)

    # La condición se evalúa sobre la barra ya cerrada; la entrada ocurre
    # en la apertura de la barra siguiente -> desplazamos una posición.
    entries = panic_condition.shift(1).fillna(False).astype(bool)

    # Salida por reversión a la media móvil (misma ventana n_ma).
    ma_exit = (close > ind["ma"]).fillna(False)

    # Salida por tiempo máximo en la operación (hold_max barras desde la
    # última entrada). Se calcula solo con información pasada: el índice
    # de la última entrada se propaga hacia adelante (ffill), sin usar
    # datos futuros.
    idx = np.arange(len(df))
    entry_idx = np.where(entries.values, idx, np.nan)
    last_entry_idx = pd.Series(entry_idx, index=df.index).ffill()
    bars_since_entry = idx - last_entry_idx.values
    hold_exit = pd.Series(bars_since_entry, index=df.index) >= hold_max
    hold_exit = hold_exit.fillna(False) & last_entry_idx.notna()

    exits = (ma_exit | hold_exit).astype(bool)

    return entries, exits