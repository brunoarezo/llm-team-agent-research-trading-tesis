import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "carry_n": (3, 30, "int"),
    "act_mult": (0.5, 3.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_entrada, carry_n, act_mult, hold_bars):
    close = df["close"]
    volume = df["volume"]
    hour = df.index.hour

    # Hora de la barra que contiene el corte de financiación diaria:
    # la barra inmediatamente posterior a la de entrada.
    crossing_hour = (hora_entrada + 1) % 24

    # Retorno de cada barra (usa solo close actual y anterior, ya cerrados).
    bar_ret = close.pct_change()

    # Retorno de las barras que cruzan el corte diario (NaN el resto del día).
    is_crossing = (hour == crossing_hour)
    crossing_vals = bar_ret.where(is_crossing)

    # Promedio de las últimas `carry_n` ventanas de rollover YA CERRADAS,
    # calculado solo sobre las propias barras de cruce (una por día).
    crossing_only = crossing_vals.dropna()
    crossing_avg = crossing_only.rolling(carry_n, min_periods=carry_n).mean()

    # Se reindexa al índice completo y se propaga hacia adelante: en la barra
    # de entrada del día D (hora_entrada), la barra de cruce de ese mismo día
    # (hora_entrada+1) todavía no ha ocurrido cronológicamente, por lo que el
    # ffill solo puede tomar el valor cerrado del cruce del día D-1 (o antes).
    # No hay uso de información futura.
    rollover_avg_known = crossing_avg.reindex(df.index).ffill()

    # Actividad de la barra previa (t-1) frente a su propia media de 50 barras,
    # ambas construidas con datos anteriores a la barra actual t.
    vol_prev = volume.shift(1)
    vol_prev_avg50 = vol_prev.rolling(50, min_periods=50).mean()
    vol_ratio = vol_prev / vol_prev_avg50

    out = pd.DataFrame(index=df.index)
    out["bar_ret"] = bar_ret
    out["rollover_avg_known"] = rollover_avg_known
    out["vol_ratio"] = vol_ratio
    out["is_entry_hour"] = is_crossing.astype(int) * 0 + (hour == hora_entrada).astype(int)
    return out


def generate_signals(df, hora_entrada, carry_n, act_mult, hold_bars):
    ind = indicators(df, hora_entrada, carry_n, act_mult, hold_bars)
    hour = df.index.hour

    entry_hour = (hour == hora_entrada)
    carry_positive = ind["rollover_avg_known"] > 0
    contained_activity = ind["vol_ratio"] <= act_mult

    entries = (entry_hour & carry_positive & contained_activity).fillna(False)
    entries = entries.astype(bool)

    # Salida incondicional `hold_bars` barras después de cada entrada.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits