import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_caida": (0.5, 3.0, "float"),     # % max de caida intradia tolerada (no se compra si la sesion ya fue un desplome)
    "umbral_euforia": (0.5, 3.0, "float"),   # % max de subida intradia tolerada (no se compra si la sesion ya fue euforica)
    "n_rango": (5, 30, "int"),               # barras para promediar el rango intradia reciente
    "cuantil_rango": (0.80, 0.97, "float"),  # cuantil (sobre 250 barras pasadas) que marca "rango excesivo"
}

# Horas de sesion de la bolsa de Tokio expresadas en la hora local del indice
# del dataset (conocimiento de calendario de mercado, no informacion derivada
# de precios futuros). Ajustar si el feed viene en otro huso horario.
HORA_APERTURA_SESION = 9   # hora de la primera barra de 1h de la sesion diurna
HORA_CIERRE_SESION = 15    # hora de la ultima barra de 1h de la sesion diurna


def _open_sesion(df):
    """Precio de apertura de la primera barra de cada sesion, propagado
    hacia adelante SOLO dentro del mismo dia (nunca hacia atras)."""
    dia = df.index.normalize()
    es_apertura = df.index.hour == HORA_APERTURA_SESION
    open_en_apertura = df["open"].where(es_apertura)
    return open_en_apertura.groupby(dia).ffill()


def indicators(df, umbral_caida, umbral_euforia, n_rango, cuantil_rango):
    es_cierre_sesion = df.index.hour == HORA_CIERRE_SESION
    es_apertura_sesion = df.index.hour == HORA_APERTURA_SESION

    open_sesion = _open_sesion(df)
    retorno_sesion = df["close"] / open_sesion - 1.0

    rango_barra = (df["high"] - df["low"]) / df["close"].shift(1)
    rango_medio = rango_barra.rolling(n_rango, min_periods=n_rango).mean()
    umbral_vol = rango_medio.rolling(250, min_periods=50).quantile(cuantil_rango)

    out = pd.DataFrame(index=df.index)
    out["retorno_sesion"] = retorno_sesion
    out["rango_medio"] = rango_medio
    out["umbral_vol"] = umbral_vol
    out["es_cierre_sesion"] = es_cierre_sesion
    out["es_apertura_sesion"] = es_apertura_sesion
    return out


def generate_signals(df, umbral_caida, umbral_euforia, n_rango, cuantil_rango):
    ind = indicators(df, umbral_caida, umbral_euforia, n_rango, cuantil_rango)

    no_desplome = ind["retorno_sesion"] > -umbral_caida / 100.0
    no_euforia = ind["retorno_sesion"] < umbral_euforia / 100.0
    vol_contenida = ind["rango_medio"] <= ind["umbral_vol"]

    entries = (
        ind["es_cierre_sesion"]
        & no_desplome
        & no_euforia
        & vol_contenida
    ).fillna(False).astype(bool)

    # Hold fijo de una barra: se sale en la barra inmediatamente siguiente al
    # hueco overnight (en la practica, la primera barra de la sesion
    # siguiente). Si esa barra de reapertura no existe en los datos, la
    # salida se aplica igualmente sobre la siguiente barra disponible,
    # cumpliendo la salida forzosa por tiempo.
    exits = entries.shift(1).fillna(False).astype(bool)

    return entries, exits