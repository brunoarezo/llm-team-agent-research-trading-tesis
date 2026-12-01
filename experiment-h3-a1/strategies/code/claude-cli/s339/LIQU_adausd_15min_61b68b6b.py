import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_drop": (1.5, 4.0, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, n_vol, k_drop, hold_bars):
    close = df["close"]
    low = df["low"]

    ret = close.pct_change()
    vol = ret.rolling(n_vol).std()

    # Umbral dinámico de caída extrema (valor negativo)
    drop_threshold = -k_drop * vol

    # Retorno y mínimo de la barra previa (t-1), usando solo datos ya cerrados
    ret_prev = ret.shift(1)
    low_prev = low.shift(1)
    low_prev2 = low.shift(2)
    close_prev2 = close.shift(2)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["drop_threshold"] = drop_threshold
    out["ret_prev"] = ret_prev
    out["low_prev"] = low_prev
    out["low_prev2"] = low_prev2
    out["close_prev2"] = close_prev2
    return out


def generate_signals(df, n_vol, k_drop, hold_bars):
    close = df["close"]
    low = df["low"]
    ind = indicators(df, n_vol, k_drop, hold_bars)

    ret_prev = ind["ret_prev"]
    drop_threshold = ind["drop_threshold"]
    low_prev = ind["low_prev"]
    low_prev2 = ind["low_prev2"]
    close_prev2 = ind["close_prev2"]

    # Condición barra t-1: caída extrema (más negativa que umbral dinámico)
    cond_drop = ret_prev < drop_threshold

    # Condición barra t (actual, ya cerrada al evaluar): no hace nuevo mínimo
    # respecto a la barra t-1 -> low(t) >= low(t-1)
    cond_no_new_low = low >= low_prev

    entries = (cond_drop & cond_no_new_low).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    low_prev_vals = low_prev.to_numpy()
    close_prev2_vals = close_prev2.to_numpy()

    for i in entry_idx:
        stop_level = low_prev_vals[i]
        recovery_level = close_prev2_vals[i]
        max_exit = min(i + hold_bars, n - 1)

        exit_i = max_exit  # por defecto: salida temporal al límite de hold_bars
        for j in range(i + 1, max_exit + 1):
            c = close_vals[j]
            # Stop: cierre cae por debajo del mínimo de la barra t-1
            if not np.isnan(stop_level) and c < stop_level:
                exit_i = j
                break
            # Recuperación: cierre alcanza el nivel previo al desplome (close t-2)
            if not np.isnan(recovery_level) and c >= recovery_level:
                exit_i = j
                break

        if exit_i < n:
            exits.iloc[exit_i] = True

    return entries, exits