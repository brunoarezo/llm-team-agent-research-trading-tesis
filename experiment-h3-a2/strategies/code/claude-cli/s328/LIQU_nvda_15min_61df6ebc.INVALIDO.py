import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_rango": (1.2, 3.0, "float"),
    "n_rango": (10, 60, "int"),
    "hold_max": (2, 20, "int"),
    "hora_corte": (14, 15, "int"),
    "tercio_umbral": (0.2, 0.45, "float"),
}


def _session_bounds(idx):
    dates = idx.normalize()
    day_start = pd.Series(idx, index=idx).groupby(dates).transform("min")
    day_end = pd.Series(idx, index=idx).groupby(dates).transform("max")
    return day_start, day_end


def indicators(df, k_rango, n_rango, hold_max, hora_corte, tercio_umbral):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rango = high - low
    # medianas usando solo barras pasadas (excluye la barra actual)
    rango_mediana = rango.shift(1).rolling(n_rango, min_periods=n_rango).median()
    vol_mediana = volume.shift(1).rolling(n_rango, min_periods=n_rango).median()

    rango_ratio = rango / rango_mediana
    vol_ratio = volume / vol_mediana

    rango_safe = rango.replace(0, np.nan)
    posicion_cierre = (close - low) / rango_safe

    bajista = close < open_

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_mediana"] = rango_mediana
    out["rango_ratio"] = rango_ratio
    out["vol_mediana"] = vol_mediana
    out["vol_ratio"] = vol_ratio
    out["posicion_cierre"] = posicion_cierre
    out["bajista"] = bajista
    return out


def generate_signals(df, k_rango, n_rango, hold_max, hora_corte, tercio_umbral):
    ind = indicators(df, k_rango, n_rango, hold_max, hora_corte, tercio_umbral)
    idx = df.index

    dates = idx.normalize()
    day_start = pd.Series(idx, index=idx).groupby(dates).transform("min")
    day_end = pd.Series(idx, index=idx).groupby(dates).transform("max")

    minutos_desde_apertura = (idx - day_start).total_seconds() / 60.0
    minutos_hasta_cierre = (day_end - idx).total_seconds() / 60.0

    en_sesion = (minutos_desde_apertura >= 0) & (minutos_hasta_cierre >= 0)
    fuera_ultima_hora = minutos_hasta_cierre > 60
    es_ultima_barra_sesion = (idx == day_end)

    cond_bajista = ind["bajista"]
    cond_rango = ind["rango_ratio"] > k_rango
    cond_volumen = ind["vol_ratio"] > 1.0
    cond_tercio_inferior = ind["posicion_cierre"] < tercio_umbral

    entries_raw = (
        cond_bajista
        & cond_rango
        & cond_volumen
        & cond_tercio_inferior
        & en_sesion
        & fuera_ultima_hora
    )
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    close_vals = df["close"].values
    high_of_entry_bar = df["high"].values

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = close_vals[i] > entry_high
            hit_hold = bars_held >= hold_max
            hit_session_end = es_ultima_barra_sesion[i]
            if hit_target or hit_hold or hit_session_end:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                bars_held = 0
        else:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_high = high_of_entry_bar[i]
                bars_held = 0

    return entries, exits