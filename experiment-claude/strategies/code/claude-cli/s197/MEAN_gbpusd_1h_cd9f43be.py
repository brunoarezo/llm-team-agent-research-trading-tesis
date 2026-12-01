import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "k_rango": (1.0, 3.0, "float"),
    "quart_frac": (0.10, 0.40, "float"),
    "hold_max": (5, 60, "int"),
    "exit_frac": (0.20, 0.80, "float"),
}


def indicators(df, atr_n, k_rango, quart_frac, hold_max, exit_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    prev_low = low.shift(1)
    prev_volume = volume.shift(1)

    # Rango de la barra y ATR calculado solo con información pasada.
    rng = high - low
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)  # ATR "en t-1", nunca incluye la barra actual

    threshold = k_rango * atr_prev
    quartil_level = low + quart_frac * rng

    # Barra detonante (evaluada con datos ya cerrados de la propia barra t)
    cond_range = rng > threshold
    cond_quartil = close < quartil_level
    cond_lower_close = close < prev_close
    detonante = (cond_range & cond_quartil & cond_lower_close).fillna(False)

    # Confirmación en la barra siguiente (t+1), ya cerrada
    detonante_prev = detonante.shift(1).fillna(False)
    cond_vol_decrece = volume < prev_volume
    cond_no_perfora = close >= prev_low
    confirm = (detonante_prev & cond_vol_decrece & cond_no_perfora).fillna(False)

    # Candidato de entrada: apertura de t+2 (fila siguiente a la confirmación)
    entry_candidate = confirm.shift(1).fillna(False)

    # Nivel objetivo de salida, calculado sobre la barra detonante t y
    # alineado a la fila donde se ejecutaría la entrada (t+2 = t + 2 filas)
    target_level = (close + exit_frac * rng).shift(2)

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["threshold"] = threshold
    out["quartil_level"] = quartil_level
    out["detonante"] = detonante.astype(float)
    out["confirm"] = confirm.astype(float)
    out["entry_candidate"] = entry_candidate.astype(float)
    out["target_level"] = target_level

    return out


def generate_signals(df, atr_n, k_rango, quart_frac, hold_max, exit_frac):
    ind = indicators(df, atr_n, k_rango, quart_frac, hold_max, exit_frac)

    n = len(df)
    close = df["close"].to_numpy()
    entry_candidate = ind["entry_candidate"].fillna(0.0).astype(bool).to_numpy()
    target = ind["target_level"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    current_target = np.nan

    for i in range(n):
        if not in_position:
            if entry_candidate[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                current_target = target[i]
        else:
            bars_held = i - entry_idx
            reached_target = (not np.isnan(current_target)) and (close[i] >= current_target)
            reached_hold = bars_held >= hold_max
            if reached_target or reached_hold:
                exits[i] = True
                in_position = False
                entry_idx = -1
                current_target = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits