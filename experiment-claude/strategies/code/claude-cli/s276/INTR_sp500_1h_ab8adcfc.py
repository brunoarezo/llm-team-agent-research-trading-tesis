import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre_eu": (10, 13, "int"),
    "hora_salida": (18, 22, "int"),
    "vol_win": (10, 60, "int"),
    "min_ret_neg": (-0.010, -0.0005, "float"),
}


def _session_open_price(df):
    """Precio de apertura de la sesión americana para cada barra (misma fecha),
    usando solo información ya materializada hasta la barra actual."""
    dates = df.index.normalize()
    first_open = df.groupby(dates)["open"].transform("first")
    return first_open


def indicators(df, hora_cierre_eu, hora_salida, vol_win, min_ret_neg):
    idx = df.index
    hours = idx.hour

    open_sesion = _session_open_price(df)
    ret_acumulado = (df["close"] - open_sesion) / open_sesion

    vol_mediana = df["volume"].rolling(window=vol_win, min_periods=vol_win).median()

    es_barra_cierre_eu = pd.Series(hours == hora_cierre_eu, index=idx)
    es_barra_salida = pd.Series(hours == hora_salida, index=idx)

    out = pd.DataFrame(index=idx)
    out["ret_acumulado_sesion"] = ret_acumulado
    out["vol_mediana"] = vol_mediana
    out["es_barra_cierre_eu"] = es_barra_cierre_eu.astype(float)
    out["es_barra_salida"] = es_barra_salida.astype(float)
    out["volume"] = df["volume"]
    return out


def generate_signals(df, hora_cierre_eu, hora_salida, vol_win, min_ret_neg):
    ind = indicators(df, hora_cierre_eu, hora_salida, vol_win, min_ret_neg)

    es_barra_cierre_eu = ind["es_barra_cierre_eu"] == 1.0
    ret_negativo = ind["ret_acumulado_sesion"] < min_ret_neg
    volumen_confirmado = df["volume"] > ind["vol_mediana"]

    entries = es_barra_cierre_eu & ret_negativo & volumen_confirmado
    entries = entries.fillna(False)

    dates = df.index.normalize()

    # Salida programada: barra de hora_salida del mismo día.
    salida_programada = (ind["es_barra_salida"] == 1.0)

    # Salida por stop: precio pierde el mínimo de la barra de entrada,
    # vigente desde la barra siguiente a la entrada hasta el resto del día.
    low_en_entrada = df["low"].where(entries)
    stop_nivel = low_en_entrada.groupby(dates).transform(
        lambda s: s.ffill()
    )
    # El stop solo puede evaluarse con información ya conocida: el nivel de
    # entrada se conoce desde la propia barra de entrada en adelante (ffill),
    # y se compara contra el precio de la barra actual (no futura).
    salida_stop = df["close"] < stop_nivel
    salida_stop = salida_stop & stop_nivel.notna()

    exits = (salida_programada | salida_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits