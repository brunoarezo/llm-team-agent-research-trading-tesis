import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_D": (0.02, 0.15, "float"),
    "hold_min": (3, 10, "int"),
    "hold_max": (10, 40, "int"),
    "banda_muerta": (0.01, 0.06, "float"),
}


def indicators(df, umbral_D, hold_min, hold_max, banda_muerta):
    window = 12
    open_ = df["open"]
    close = df["close"]
    volume = df["volume"]

    up = (close > open_).astype(float)

    # C: fracción de barras al alza en la ventana de 12 barras
    C = up.rolling(window=window, min_periods=window).mean()

    # F: fracción del volumen total de la ventana que cayó en barras al alza
    up_volume = volume.where(close > open_, 0.0)
    sum_up_volume = up_volume.rolling(window=window, min_periods=window).sum()
    sum_total_volume = volume.rolling(window=window, min_periods=window).sum()
    F = sum_up_volume / sum_total_volume.replace(0.0, np.nan)

    D = F - C

    out = pd.DataFrame(index=df.index)
    out["C"] = C
    out["F"] = F
    out["D"] = D
    return out


def generate_signals(df, umbral_D, hold_min, hold_max, banda_muerta):
    ind = indicators(df, umbral_D, hold_min, hold_max, banda_muerta)
    C = ind["C"]
    D = ind["D"]

    n = len(df)
    index = df.index

    # Hora del bróker: no se puede operar (entrar ni salir) en barras de hora 00:00
    try:
        hour = pd.Series(index.hour, index=index)
    except AttributeError:
        hour = pd.Series(np.zeros(n), index=index)
    operable = (hour != 0)

    C_vals = C.to_numpy()
    D_vals = D.to_numpy()
    operable_vals = operable.to_numpy()

    entry_cond = (~np.isnan(C_vals)) & (~np.isnan(D_vals)) & (C_vals >= 0.5) & (D_vals >= umbral_D)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    pending_entry = False  # condición de entrada cumplida pero diferida por hora no operable
    pending_exit = False   # condición de salida cumplida pero diferida por hora no operable

    exit_threshold = umbral_D - banda_muerta

    for i in range(n):
        if not in_position:
            # Si hay una entrada pendiente de una barra anterior (no operable),
            # se ejecuta en la primera barra operable, siempre que la condición
            # siga cumpliéndose en la barra actual.
            if pending_entry:
                if operable_vals[i] and entry_cond[i]:
                    entries[i] = True
                    in_position = True
                    bars_since_entry = 0
                    pending_entry = False
                    continue
                else:
                    pending_entry = False

            if entry_cond[i]:
                if operable_vals[i]:
                    entries[i] = True
                    in_position = True
                    bars_since_entry = 0
                else:
                    pending_entry = True
        else:
            bars_since_entry += 1

            # Si hay una salida pendiente diferida, se ejecuta en la primera
            # barra operable disponible.
            if pending_exit:
                if operable_vals[i]:
                    exits[i] = True
                    in_position = False
                    pending_exit = False
                continue

            if bars_since_entry >= hold_min:
                d_val = D_vals[i]
                disappearance = (not np.isnan(d_val)) and (d_val < exit_threshold)
                timeout = bars_since_entry >= hold_max

                if disappearance or timeout:
                    if operable_vals[i]:
                        exits[i] = True
                        in_position = False
                    else:
                        pending_exit = True

    entries = pd.Series(entries, index=index)
    exits = pd.Series(exits, index=index)
    return entries, exits