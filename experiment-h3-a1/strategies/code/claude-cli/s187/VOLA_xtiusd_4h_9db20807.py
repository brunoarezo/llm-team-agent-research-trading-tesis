import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "ref_win": (10, 60, "int"),
    "ratio_contraccion": (0.4, 0.9, "float"),
    "ratio_actividad": (0.8, 1.3, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, atr_n, ref_win, ratio_contraccion, ratio_actividad, hold_bars):
    # hold_bars no participa en el cálculo de indicadores continuos; solo
    # afecta la lógica de salida en generate_signals. Se declara igualmente
    # para mantener la firma idéntica a PARAM_SPACE.
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median = atr.rolling(ref_win, min_periods=ref_win).median()
    contraction_ratio = atr / atr_median

    vol_mean = volume.rolling(ref_win, min_periods=ref_win).mean()
    activity_ratio = volume / vol_mean

    midpoint = (high + low) / 2.0
    close_vs_mid = close - midpoint

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_median": atr_median,
            "contraction_ratio": contraction_ratio,
            "activity_ratio": activity_ratio,
            "midpoint": midpoint,
            "close_vs_mid": close_vs_mid,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, ref_win, ratio_contraccion, ratio_actividad, hold_bars):
    ind = indicators(df, atr_n, ref_win, ratio_contraccion, ratio_actividad, hold_bars)

    contraction_ok = (ind["contraction_ratio"] < ratio_contraccion).fillna(False)
    activity_ok = (ind["activity_ratio"] >= ratio_actividad).fillna(False)
    no_bearish_rejection = (ind["close_vs_mid"] >= 0).fillna(False)

    setup = contraction_ok & activity_ok & no_bearish_rejection

    # La barra `setup` se confirma con su propio cierre; la entrada ocurre
    # en la apertura de la barra siguiente -> desplazamos 1 paso hacia
    # adelante (información estrictamente pasada, sin mirar al futuro).
    entry_signal = setup.shift(1).fillna(False)

    # Condición de fin de compresión: el ATR vuelve a superar su mediana.
    compression_over = (ind["atr"] > ind["atr_median"]).fillna(False)

    entries_arr = entry_signal.to_numpy(dtype=bool)
    early_exit_arr = compression_over.to_numpy(dtype=bool)

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    bars_held = 0

    for i in range(n):
        if in_pos:
            bars_held += 1
            if early_exit_arr[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_pos = False
                bars_held = 0

        if entries_arr[i] and not in_pos:
            in_pos = True
            bars_held = 0

    entries = pd.Series(entries_arr, index=df.index, dtype=bool)
    exits = pd.Series(exits_arr, index=df.index, dtype=bool)

    return entries, exits