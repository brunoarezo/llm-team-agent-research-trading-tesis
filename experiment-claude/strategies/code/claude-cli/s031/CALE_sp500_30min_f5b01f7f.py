import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_ini": (9.0, 10.5, "float"),      # hora (decimal) de arranque de la sesión de contado americana
    "h_ent": (13.5, 15.5, "float"),     # hora (decimal) del tramo final de la sesión, antes del cierre
    "umbral_deb": (0.001, 0.02, "float"),  # caida acumulada minima desde la apertura de sesion (fraccion)
    "hold_n": (1, 8, "int"),            # barras de 30min que se mantiene la posicion tras la entrada
}


def _hora_decimal(idx):
    return idx.hour + idx.minute / 60.0


def indicators(df, h_ini, h_ent, umbral_deb, hold_n):
    idx = df.index
    hour_frac = pd.Series(_hora_decimal(idx), index=idx)
    day_key = pd.Series(idx.date, index=idx)

    # primera barra del dia cuya hora >= h_ini: marca el arranque de la sesion de contado
    cond_sesion = hour_frac >= h_ini
    primera_barra_sesion = cond_sesion & (cond_sesion.groupby(day_key).cumsum() == 1)

    # apertura de sesion, propagada hacia adelante dentro del mismo dia (causal, sin look-ahead)
    open_sesion_raw = df["open"].where(primera_barra_sesion)
    open_sesion = open_sesion_raw.groupby(day_key).ffill()

    # rendimiento acumulado de la sesion sobre barras ya cerradas
    ret_sesion = df["close"] / open_sesion - 1.0

    # distancia de cada barra a la hora de entrada objetivo (tramo final antes del cierre)
    dist_h_ent = (hour_frac - h_ent).abs()

    out = pd.DataFrame(index=idx)
    out["hour_frac"] = hour_frac
    out["open_sesion"] = open_sesion
    out["ret_sesion"] = ret_sesion
    out["dist_h_ent"] = dist_h_ent
    return out


def generate_signals(df, h_ini, h_ent, umbral_deb, hold_n):
    ind = indicators(df, h_ini, h_ent, umbral_deb, hold_n)

    open_valido = ind["open_sesion"].notna() & (ind["open_sesion"] != 0)
    # la barra de entrada es la mas cercana a h_ent (tolerancia de media barra, 0.25h)
    barra_entrada = ind["dist_h_ent"] < 0.25
    sesion_debil = ind["ret_sesion"] < -umbral_deb

    entries = (barra_entrada & sesion_debil & open_valido).fillna(False)
    entries = entries.astype(bool)

    # salida hold_n barras despues de la entrada (cae en la sesion siguiente si se sale del rango)
    exits = entries.shift(hold_n).fillna(False).astype(bool)

    return entries, exits