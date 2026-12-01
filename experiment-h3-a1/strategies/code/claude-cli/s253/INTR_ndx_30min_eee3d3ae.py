import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (18, 22, "int"),        # hora GMT de inicio de la ventana post-cierre (centrado en 21)
    "ventana_horas": (1, 5, "int"),     # duracion de la ventana en horas (centrado en 2 -> 21 a 23)
    "frac_vol": (0.3, 0.9, "float"),    # fraccion de la mediana de volumen para considerar vacio de liquidez
    "ventana_ref": (15, 65, "int"),     # numero de sesiones previas para la mediana de volumen por franja horaria
    "hold_bars": (1, 8, "int"),         # barras que se mantiene la posicion tras la entrada
}


def _hours_in_window(hora_ini, ventana_horas):
    # Conjunto de horas (0-23) que forman la ventana, soportando el cruce de medianoche.
    return [int(h) % 24 for h in range(int(hora_ini), int(hora_ini) + int(ventana_horas))]


def indicators(df, hora_ini, ventana_horas, frac_vol, ventana_ref, hold_bars):
    idx = df.index
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Clave de franja horaria exacta (hora*100+minuto) para comparar cada barra
    # solo contra la misma franja de sesiones anteriores.
    slot_key = idx.hour * 100 + idx.minute

    min_periods = max(5, int(ventana_ref) // 4)

    # Mediana de volumen de esa misma franja horaria, usando SOLO sesiones
    # estrictamente anteriores (shift(1) antes del rolling -> sin lookahead).
    vol_series = pd.Series(volume.values, index=idx)
    median_vol_slot = (
        vol_series
        .groupby(slot_key)
        .transform(lambda s: s.shift(1).rolling(window=int(ventana_ref), min_periods=min_periods).median())
    )
    median_vol_slot.index = idx

    # Ratio de volumen de la barra cerrada frente a su norma horaria (continuo).
    vol_ratio = volume / median_vol_slot.replace(0, np.nan)

    # Posicion del cierre dentro del rango de la propia barra (continuo, 0=low, 1=high).
    rango = (high - low)
    pos_in_range = (close - low) / rango.replace(0, np.nan)

    # Indicador de pertenencia a la ventana horaria post-cierre (0/1, pero derivado
    # solo de parametros y de la marca temporal de la barra: no usa datos futuros).
    horas_validas = set(_hours_in_window(hora_ini, ventana_horas))
    in_window = idx.hour.to_series(index=idx).isin(horas_validas).astype(float)

    out = pd.DataFrame(index=idx)
    out["median_vol_slot"] = median_vol_slot
    out["vol_ratio"] = vol_ratio
    out["pos_in_range"] = pos_in_range
    out["in_window"] = in_window
    return out


def generate_signals(df, hora_ini, ventana_horas, frac_vol, ventana_ref, hold_bars):
    ind = indicators(df, hora_ini, ventana_horas, frac_vol, ventana_ref, hold_bars)

    vol_ratio = ind["vol_ratio"]
    pos_in_range = ind["pos_in_range"]
    in_window = ind["in_window"] > 0.5

    vacio_liquidez = vol_ratio < frac_vol
    tercio_inferior = pos_in_range <= (1.0 / 3.0)

    entries = (in_window & vacio_liquidez & tercio_inferior).fillna(False)
    entries = entries.astype(bool)

    # Salida hold_bars barras despues de cada entrada: usa entradas PASADAS
    # (shift positivo mira hacia atras en el tiempo), sin informacion futura.
    exits = entries.shift(int(hold_bars)).fillna(False).astype(bool)

    return entries, exits