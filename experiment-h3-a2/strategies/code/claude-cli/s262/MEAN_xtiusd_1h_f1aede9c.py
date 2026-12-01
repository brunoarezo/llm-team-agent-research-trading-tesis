import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),          # ventana para el rango verdadero medio (ATR)
    "range_mult": (1.2, 3.5, "float"),  # cuanto debe superar el rango de la barra al ATR medio previo
    "close_pct": (0.05, 0.45, "float"),  # umbral: cierre en este percentil inferior del rango high-low
    "mom_n": (3, 20, "int"),          # barras para el retorno acumulado reciente (debe ser negativo)
    "target_atr": (0.3, 2.5, "float"),  # objetivo de salida en múltiplos del ATR medio
}

# Horizonte máximo de tenencia, fijo (no es un parámetro libre: no cambia
# entradas y solo actúa como límite de seguridad sobre la salida temporal).
_HOLD_MAX_BARS = 24


def indicators(df, atr_n, range_mult, close_pct, mom_n, target_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Media del rango verdadero de las atr_n barras PREVIAS (excluye la barra
    # actual para no contaminar el umbral con el propio evento extremo).
    atr_avg = true_range.rolling(atr_n).mean().shift(1)

    range_ratio = true_range / atr_avg

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range  # 0 = cierre en el mínimo, 1 = en el máximo

    momentum = close.pct_change(mom_n)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_avg"] = atr_avg
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["momentum"] = momentum
    return out


def generate_signals(df, atr_n, range_mult, close_pct, mom_n, target_atr):
    ind = indicators(df, atr_n, range_mult, close_pct, mom_n, target_atr)

    raw_signal = (
        (ind["range_ratio"] > range_mult)
        & (ind["close_pos"] <= close_pct)
        & (ind["momentum"] < 0.0)
    ).fillna(False)

    # La señal se evalúa con la barra t ya cerrada; la entrada real ocurre en
    # la apertura de la barra siguiente.
    candidate_entry = raw_signal.shift(1).fillna(False)

    open_arr = df["open"].to_numpy(dtype=float)
    close_arr = df["close"].to_numpy(dtype=float)
    atr_arr = ind["atr_avg"].ffill().to_numpy(dtype=float)
    cand_arr = candidate_entry.to_numpy(dtype=bool)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    entry_open = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_pos:
            bars_held += 1
            atr_ok = not np.isnan(entry_atr)
            target = entry_open + target_atr * entry_atr if atr_ok else np.nan
            hit_target = atr_ok and (close_arr[i] > target)
            if hit_target or bars_held >= _HOLD_MAX_BARS:
                exits_arr[i] = True
                in_pos = False

        if (not in_pos) and cand_arr[i] and not np.isnan(atr_arr[i]):
            entries_arr[i] = True
            in_pos = True
            entry_open = open_arr[i]
            entry_atr = atr_arr[i]
            bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits