import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (12.0, 22.0, "float"),   # hora UTC (>=) dentro del domingo para considerar la entrada
    "hora_ref": (12.0, 20.0, "float"),       # hora UTC de referencia del cierre del viernes
    "umbral_ret": (-0.05, 0.05, "float"),    # retorno máximo del fin de semana (viernes ref -> barra actual) para disparar
    "hold_bars": (2, 12, "int"),             # barras de 4h que se mantiene la posición
    "tp_pct": (0.01, 0.10, "float"),         # take-profit anticipado
}


def indicators(df, hora_entrada, hora_ref, umbral_ret, hold_bars, tp_pct):
    close = df["close"]
    idx = df.index

    weekday = pd.Series(idx.dayofweek, index=idx)   # Monday=0 ... Sunday=6
    hour = pd.Series(idx.hour, index=idx)

    # Cierre del viernes en la hora de referencia (o la última barra del viernes
    # con hora <= hora_ref). Se propaga hacia adelante SOLO con datos pasados
    # (ffill es causal: cada valor usa exclusivamente observaciones anteriores).
    friday_candidate = close.where((weekday == 4) & (hour <= hora_ref))
    friday_ref_close = friday_candidate.ffill()

    # Retorno acumulado desde el cierre de referencia del viernes hasta la barra actual.
    weekend_return = (close / friday_ref_close) - 1.0

    is_weekend_entry_window = (weekday == 6) & (hour >= hora_entrada)

    out = pd.DataFrame(index=idx)
    out["weekday"] = weekday
    out["hour"] = hour
    out["friday_ref_close"] = friday_ref_close
    out["weekend_return"] = weekend_return
    out["is_weekend_entry_window"] = is_weekend_entry_window.astype(float)
    out["entry_condition"] = (is_weekend_entry_window & (weekend_return <= umbral_ret)).astype(float)
    return out


def generate_signals(df, hora_entrada, hora_ref, umbral_ret, hold_bars, tp_pct):
    close = df["close"]
    idx = df.index
    n = len(df)

    weekday = idx.dayofweek
    hour = idx.hour

    friday_candidate = close.where((weekday == 4) & (hour <= hora_ref))
    friday_ref_close = friday_candidate.ffill()
    weekend_return = (close / friday_ref_close) - 1.0

    entry_condition = (weekday == 6) & (hour >= hora_entrada) & (weekend_return <= umbral_ret)
    entry_condition = entry_condition.fillna(False).to_numpy()

    close_vals = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    bars_since_entry = 0

    for i in range(n):
        if not in_position:
            if entry_condition[i]:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            tp_hit = close_vals[i] >= entry_price * (1.0 + tp_pct)
            time_hit = bars_since_entry >= hold_bars
            if tp_hit or time_hit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_since_entry = 0

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits