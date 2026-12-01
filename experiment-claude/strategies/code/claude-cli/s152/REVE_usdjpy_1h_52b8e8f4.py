import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ext": (6, 24, "int"),       # nº de barras de la extensión previa (ventana de sesión europea/americana)
    "atr_n": (5, 30, "int"),       # periodo del ATR usado para normalizar la extensión
    "k_ext": (0.5, 3.0, "float"),  # umbral de extensión en múltiplos de ATR
    "hold_bars": (2, 20, "int"),   # nº máximo de barras en posición
    "hora_fix": (0, 23, "int"),    # hora (según índice del dataframe) de la ventana de fijación de Tokio
}


def indicators(df, n_ext, atr_n, k_ext, hold_bars, hora_fix):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Extensión acumulada en precio de las n_ext barras previas (incluye la barra actual, ya cerrada)
    price_change_ext = close - close.shift(n_ext)
    ext_threshold = -k_ext * atr

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    close_ref_level = close.shift(n_ext)  # cierre de la barra anterior al inicio de la extensión

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["price_change_ext"] = price_change_ext
    out["ext_threshold"] = ext_threshold
    out["close_pos_in_range"] = close_pos_in_range
    out["close_ref_level"] = close_ref_level
    out["hour"] = df.index.hour
    return out


def generate_signals(df, n_ext, atr_n, k_ext, hold_bars, hora_fix):
    ind = indicators(df, n_ext, atr_n, k_ext, hold_bars, hora_fix)
    close = df["close"]
    n = len(df)

    trigger = (
        (ind["hour"] == hora_fix)
        & (ind["price_change_ext"] < ind["ext_threshold"])
        & (ind["close_pos_in_range"] > 0.5)
    )
    trigger = trigger.fillna(False).to_numpy()

    close_vals = close.to_numpy()
    ref_vals = ind["close_ref_level"].to_numpy()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    ref_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = (not np.isnan(ref_level)) and (close_vals[i] > ref_level)
            timed_out = bars_held >= hold_bars
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False

        if not in_position:
            if trigger[i] and not np.isnan(ref_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                ref_level = ref_vals[i]

    return entries, exits