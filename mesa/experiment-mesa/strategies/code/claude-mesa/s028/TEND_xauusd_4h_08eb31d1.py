import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (8, 30, "int"),
    "eficiencia_min": (0.15, 0.60, "float"),
    "suelo_ventana": (3, 8, "int"),
    "tenencia": (4, 14, "int"),
}


def indicators(df, ventana, eficiencia_min, suelo_ventana, tenencia):
    close = df["close"]
    low = df["low"]

    avance_neto = close - close.shift(ventana)

    diffs_abs = close.diff().abs()
    recorrido_total = diffs_abs.rolling(window=ventana, min_periods=ventana).sum()

    eficiencia = avance_neto / recorrido_total.replace(0, np.nan)

    min_low_reciente = low.rolling(window=suelo_ventana, min_periods=suelo_ventana).min()
    min_low_previo = min_low_reciente.shift(suelo_ventana)

    suelo_ascendente = min_low_reciente > min_low_previo

    out = pd.DataFrame(index=df.index)
    out["avance_neto"] = avance_neto
    out["recorrido_total"] = recorrido_total
    out["eficiencia"] = eficiencia
    out["min_low_reciente"] = min_low_reciente
    out["min_low_previo"] = min_low_previo
    out["suelo_ascendente"] = suelo_ascendente.astype(float)
    return out


def generate_signals(df, ventana, eficiencia_min, suelo_ventana, tenencia):
    ind = indicators(df, ventana, eficiencia_min, suelo_ventana, tenencia)
    close = df["close"]

    not_midnight = df.index.hour != 0

    cond_avance = close > close.shift(ventana)
    cond_eficiencia = ind["eficiencia"] >= eficiencia_min
    cond_suelo = ind["suelo_ascendente"] > 0.5

    entries = cond_avance & cond_eficiencia & cond_suelo & not_midnight
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    min_low_prev = ind["min_low_reciente"].to_numpy()
    low_arr = df["low"].to_numpy()
    close_arr = close.to_numpy()
    hours = df.index.hour.to_numpy()

    in_position = False
    exit_target = -1
    stop_level = np.nan

    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                in_position = True
                stop_level = min_low_prev[i]
                exit_target = i + tenencia
        else:
            hit_stop = close_arr[i] < stop_level if not np.isnan(stop_level) else False
            hit_time = i >= exit_target

            if hit_stop:
                exits.iloc[i] = True
                in_position = False
                stop_level = np.nan
            elif hit_time:
                if hours[i] == 0:
                    # posponer liquidacion a la siguiente barra
                    exit_target = i + 1
                else:
                    exits.iloc[i] = True
                    in_position = False
                    stop_level = np.nan

    return entries, exits