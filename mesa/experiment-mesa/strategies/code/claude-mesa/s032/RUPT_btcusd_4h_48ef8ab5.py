import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N": (36, 52, "int"),
    "q_hi": (0.82, 0.86, "float"),
    "v_mult": (1.15, 1.35, "float"),
    "hold_max": (2, 4, "int"),
}


def _broker_hour(idx):
    try:
        return idx.hour
    except AttributeError:
        return pd.Series(idx).dt.hour.values


def indicators(df, N, q_hi, v_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    hours = pd.Series(_broker_hour(df.index), index=df.index)
    operable = hours != 0

    # Cuantil alto y mediana de close en ventana pasada [t-N..t-1]
    q_hi_level = close.shift(1).rolling(N, min_periods=N).quantile(q_hi)
    median_close = close.shift(1).rolling(N, min_periods=N).median()

    # Mediana de volumen para la misma hora del bróker, últimas 20 ocurrencias,
    # cerradas en t-1 o antes (shift(1) para no usar la barra actual).
    vol_shifted = volume.shift(1)
    vol_by_hour_median = pd.Series(index=df.index, dtype=float)
    for h in hours.unique():
        mask = hours == h
        sub = vol_shifted[mask]
        med = sub.rolling(20, min_periods=20).median()
        vol_by_hour_median.loc[mask] = med.values

    breakout_now = close > q_hi_level
    breakout_prev = close.shift(1) > q_hi_level.shift(1)
    first_conquest = breakout_now & (~breakout_prev.fillna(False))

    vol_ratification = volume > (v_mult * vol_by_hour_median)

    out = pd.DataFrame(index=df.index)
    out["q_hi_level"] = q_hi_level
    out["median_close"] = median_close
    out["vol_by_hour_median"] = vol_by_hour_median
    out["breakout_now"] = breakout_now.astype(float)
    out["first_conquest"] = first_conquest.astype(float)
    out["vol_ratification"] = vol_ratification.astype(float)
    out["operable"] = operable.astype(float)

    return out


def generate_signals(df, N, q_hi, v_mult, hold_max):
    close = df["close"]
    ind = indicators(df, N, q_hi, v_mult, hold_max)

    hours = pd.Series(_broker_hour(df.index), index=df.index)
    operable = hours != 0

    raw_entry = (
        operable
        & (ind["first_conquest"] == 1.0)
        & (ind["vol_ratification"] == 1.0)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    cooldown_remaining = 0
    pending_exit = False  # salida calculada pero esperando barra operable

    median_close = ind["median_close"]

    for i in range(n):
        idx = df.index[i]
        is_operable = bool(operable.iloc[i])

        # Gestión de posición abierta
        if in_position:
            if is_operable:
                bars_in_position += 1
                hit_hold = bars_in_position >= hold_max
                hit_median = False
                mc = median_close.iloc[i]
                if not math.isnan(mc) if isinstance(mc, float) else pd.notna(mc):
                    hit_median = close.iloc[i] < mc
                if pending_exit or hit_hold or hit_media if False else (pending_exit or hit_hold or hit_median):
                    exits.iloc[i] = True
                    in_position = False
                    bars_in_position = 0
                    pending_exit = False
                    cooldown_remaining = 3
                    continue
            else:
                # barra no operable: la condición de salida, si surgiera, se
                # traslada a la siguiente barra operable. No se evalúa salida
                # aquí para no usar una barra no operable como cierre.
                pass
            continue

        # Fuera de posición: cooldown (compuerta de re-armado)
        if cooldown_remaining > 0:
            if is_operable:
                cooldown_remaining -= 1
            continue

        if is_operable and bool(raw_entry.iloc[i]):
            entries.iloc[i] = True
            in_position = True
            bars_in_position = 0

    return entries, exits