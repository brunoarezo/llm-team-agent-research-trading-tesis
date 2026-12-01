import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_atr": (5, 30, "int"),
    "mult_rango": (1.2, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def indicators(df, ventana_atr, mult_rango, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    true_range = _true_range(df)

    # Media del rango verdadero de las ventana_atr barras PREVIAS (causal,
    # excluye la barra actual para poder detectar su expansion relativa).
    avg_true_range = true_range.shift(1).rolling(ventana_atr).mean()

    # Minimo de las ventana_atr barras PREVIAS (excluye la barra actual).
    low_min_prev = low.shift(1).rolling(ventana_atr).min()

    rng = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / rng

    cond_expansion = true_range > (mult_rango * avg_true_range)
    cond_no_new_low = low > low_min_prev
    cond_upper_third = close_position >= (2.0 / 3.0)

    signal = (
        cond_expansion.fillna(False)
        & cond_no_new_low.fillna(False)
        & cond_upper_third.fillna(False)
    )

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["avg_true_range"] = avg_true_range
    out["low_min_prev"] = low_min_prev
    out["close_position"] = close_position
    out["cond_expansion"] = cond_expansion.astype(float)
    out["cond_no_new_low"] = cond_no_new_low.astype(float)
    out["cond_upper_third"] = cond_upper_third.astype(float)
    out["signal"] = signal.astype(float)
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, ventana_atr, mult_rango, hold_max):
    ind = indicators(df, ventana_atr, mult_rango, hold_max)

    true_range = ind["true_range"].to_numpy()
    avg_true_range = ind["avg_true_range"].to_numpy()
    signal = ind["signal"].to_numpy().astype(bool)

    # Entrar en la apertura de la barra SIGUIENTE a la barra de senal.
    entry_trigger = np.zeros(len(df), dtype=bool)
    entry_trigger[1:] = signal[:-1]

    low_vals = df["low"].to_numpy()
    close_vals = df["close"].to_numpy()

    entries = np.zeros(len(df), dtype=bool)
    exits = np.zeros(len(df), dtype=bool)

    in_position = False
    bars_held = 0
    entry_signal_low = np.nan

    n = len(df)
    for i in range(n):
        if in_position:
            bars_held += 1

            stop_hit = close_vals[i] < entry_signal_low

            atr_i = avg_true_range[i]
            normalized = (not np.isnan(atr_i)) and (true_range[i] < atr_i)

            time_exit = bars_held >= hold_max

            if stop_hit or normalized or time_exit:
                exits[i] = True
                in_position = False
                bars_held = 0
                entry_signal_low = np.nan

        if (not in_position) and entry_trigger[i]:
            entries[i] = True
            in_position = True
            bars_held = 0
            # La barra de senal es la anterior a la barra de entrada.
            entry_signal_low = low_vals[i - 1] if i - 1 >= 0 else low_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits