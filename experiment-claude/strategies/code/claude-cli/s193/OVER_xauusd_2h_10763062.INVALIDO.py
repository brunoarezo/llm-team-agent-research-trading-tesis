import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (0, 23, "int"),   # hora (0-23) en la que cierra la barra de 2h que marca el cierre americano
    "v_n": (5, 60, "int"),           # ventana (en días/ocurrencias de esa hora) para la mediana de volumen
    "r_n": (5, 60, "int"),           # ventana (en barras de 2h) para la mediana del rango high-low
    "hold_bars": (2, 20, "int"),     # nº de barras de 2h que se mantiene la posición
    "vol_mult": (0.5, 1.5, "float"), # multiplicador sobre la mediana de volumen para fijar el umbral
}


def indicators(df, hora_cierre, v_n, r_n, hold_bars, vol_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    hour = pd.Series(df.index.hour, index=df.index)
    is_target_hour = hour == hora_cierre

    min_periods_v = max(2, v_n // 3)
    min_periods_r = max(2, r_n // 3)

    # Mediana de volumen de la misma hora, usando SOLO ocurrencias pasadas de esa hora
    # (se aísla la subserie de la hora objetivo, se desplaza 1 posición dentro de esa
    # subserie y se calcula la mediana móvil, para no usar el propio valor actual).
    vol_same_hour = volume.where(is_target_hour).dropna()
    vol_median_same_hour = (
        vol_same_hour.shift(1)
        .rolling(window=v_n, min_periods=min_periods_v)
        .median()
    )
    vol_median_full = vol_median_same_hour.reindex(df.index)

    # Rango high-low de cada barra y su mediana móvil pasada (todas las barras de 2h)
    rango = high - low
    rango_median = (
        rango.shift(1)
        .rolling(window=r_n, min_periods=min_periods_r)
        .median()
    )

    vol_threshold = vol_median_full * vol_mult

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["is_target_hour"] = is_target_hour.astype(float)
    out["volume"] = volume
    out["vol_median_same_hour"] = vol_median_full
    out["vol_threshold"] = vol_threshold
    out["rango"] = rango
    out["rango_median"] = rango_median
    return out


def generate_signals(df, hora_cierre, v_n, r_n, hold_bars, vol_mult):
    ind = indicators(df, hora_cierre, v_n, r_n, hold_bars, vol_mult)

    is_target_hour = ind["is_target_hour"] > 0.5
    cond_vol = ind["volume"] < ind["vol_threshold"]
    cond_rango = ind["rango"] < ind["rango_median"]

    entries = (is_target_hour & cond_vol & cond_rango).fillna(False)
    entries = entries.astype(bool)

    # Salida fija: hold_bars barras de 2h después de la entrada, sin más condiciones.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits