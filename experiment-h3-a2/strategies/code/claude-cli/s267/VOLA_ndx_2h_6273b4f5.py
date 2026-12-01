import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "vol_k": (1.0, 3.0, "float"),
    "close_pos_thr": (0.55, 0.85, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, vol_k, close_pos_thr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    range_threshold = vol_k * atr

    # posición del cierre dentro del rango de la barra (0 = mínimo, 1 = máximo)
    denom = bar_range.replace(0.0, np.nan)
    close_pos = (close - low) / denom

    is_expansion = (bar_range > range_threshold) & (close_pos >= close_pos_thr)

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "range_threshold": range_threshold,
            "close_pos": close_pos,
            "is_expansion": is_expansion.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, vol_k, close_pos_thr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, atr_n, vol_k, close_pos_thr, hold_bars)
    is_expansion = ind["is_expansion"] > 0.5

    # La barra de expansión ya cerró; usamos su high/low de referencia
    # desplazados una barra para evaluarlos en la barra SIGUIENTE (actual),
    # sin usar información futura: en el momento t solo miramos si la barra
    # t-1 fue de expansión y si t confirma la ausencia de continuación.
    expansion_prev = is_expansion.shift(1).fillna(False)
    expansion_high_prev = high.shift(1)
    expansion_low_prev = low.shift(1)

    # Ausencia de continuación: la barra actual (que sigue a la de expansión)
    # no supera el máximo de la barra de expansión, y su cierre lo confirma.
    no_continuation = close <= expansion_high_prev

    entries = expansion_prev & no_continuation
    entries = entries.fillna(False)

    # --- Salidas ---
    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    # mínimo estructural de la barra de expansión (barra t-1 respecto a la entrada en t)
    struct_low_arr = expansion_low_prev.to_numpy()

    for i in entry_idx:
        struct_low = struct_low_arr[i]
        exit_i = None
        # buscar desde la barra siguiente a la entrada
        limit = min(i + hold_bars, n - 1)
        for j in range(i + 1, n):
            if not np.isnan(struct_low) and close_arr[j] < struct_low:
                exit_i = j
                break
            if j >= limit:
                exit_i = j
                break
        if exit_i is not None:
            exits.iloc[exit_i] = True

    return entries, exits