import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.0002, 0.0030, "float"),   # retorno minimo de la sesion asiatica cerrada (centro ~0.16%)
    "n_sesiones": (10, 30, "int"),              # ventana de sesiones asiaticas previas para la mediana de volumen (centro 20)
    "vol_mult": (0.7, 1.3, "float"),            # multiplicador sobre la mediana de volumen exigida (centro 1.0)
    "stop_buffer": (0.0, 0.0060, "float"),      # colchon bajo el minimo asiatico para el stop estructural (centro ~0.3%)
}

# Horas de barra (asumiendo indice horario en una misma zona horaria de referencia).
# Sesion asiatica: barras que abren entre las 00:00 y las 07:00 (8 barras, cierra a las 08:00).
# Sesion europea: desde la barra que abre a las 08:00 hasta la que abre a las 12:00
# (ultima barra completa antes de la apertura de Nueva York a las 13:00).
ASIA_END_HOUR = 8
EUROPE_OPEN_HOUR = 8
EUROPE_LAST_HOUR = 12


def _resumen_sesion_asiatica(df):
    """
    Agrega, por dia calendario, los datos de la sesion asiatica (horas 0-7)
    usando UNICAMENTE barras de esa franja horaria. Como esas barras siempre
    ocurren cronologicamente antes que las barras europeas del mismo dia
    (horas >= 8), el resultado puede exponerse de forma segura a partir de la
    primera barra europea sin incorporar informacion futura.
    """
    hora = df.index.hour
    fecha = pd.Series(df.index.normalize(), index=df.index)

    asia_mask = hora < ASIA_END_HOUR

    asia_open = df["open"].where(asia_mask)
    asia_close = df["close"].where(asia_mask)
    asia_low = df["low"].where(asia_mask)
    asia_vol = df["volume"].where(asia_mask)

    diario = pd.DataFrame({
        "asia_open": asia_open.groupby(fecha).transform("first"),
        "asia_close": asia_close.groupby(fecha).transform("last"),
        "asia_low": asia_low.groupby(fecha).transform("min"),
        "asia_vol": asia_vol.groupby(fecha).transform("sum"),
    })
    diario["fecha"] = fecha

    resumen = diario.groupby("fecha").last().sort_index()
    return resumen


def indicators(df, umbral_ret, n_sesiones, vol_mult, stop_buffer):
    hora = pd.Series(df.index.hour, index=df.index)
    fecha = pd.Series(df.index.normalize(), index=df.index)

    resumen = _resumen_sesion_asiatica(df)
    resumen["retorno_asia"] = resumen["asia_close"] / resumen["asia_open"] - 1.0
    # Mediana de las ultimas n_sesiones sesiones asiaticas CERRADAS, excluyendo
    # la del dia actual (shift(1) evita usar la sesion recien cerrada como
    # parte de su propia referencia historica).
    resumen["vol_mediana_prev"] = (
        resumen["asia_vol"].shift(1).rolling(window=int(n_sesiones), min_periods=int(n_sesiones)).median()
    )

    en_o_tras_europa = hora >= EUROPE_OPEN_HOUR

    retorno_asia = fecha.map(resumen["retorno_asia"]).where(en_o_tras_europa)
    vol_asia = fecha.map(resumen["asia_vol"]).where(en_o_tras_europa)
    vol_mediana_prev = fecha.map(resumen["vol_mediana_prev"]).where(en_o_tras_europa)
    asia_low = fecha.map(resumen["asia_low"]).where(en_o_tras_europa)
    nivel_stop = asia_low * (1.0 - stop_buffer)

    out = pd.DataFrame(index=df.index)
    out["hora"] = hora
    out["retorno_asia"] = retorno_asia
    out["vol_asia"] = vol_asia
    out["vol_mediana_prev"] = vol_mediana_prev
    out["asia_low"] = asia_low
    out["nivel_stop"] = nivel_stop
    out["umbral_vol"] = vol_mediana_prev * vol_mult
    return out


def generate_signals(df, umbral_ret, n_sesiones, vol_mult, stop_buffer):
    ind = indicators(df, umbral_ret, n_sesiones, vol_mult, stop_buffer)
    hora = ind["hora"]

    condicion_retorno = ind["retorno_asia"] > umbral_ret
    condicion_volumen = ind["vol_asia"] > ind["umbral_vol"]

    entradas = (hora == EUROPE_OPEN_HOUR) & condicion_retorno & condicion_volumen
    entradas = entradas.fillna(False)

    salida_temporal = hora == EUROPE_LAST_HOUR
    en_sesion_europea = (hora > EUROPE_OPEN_HOUR) & (hora <= EUROPE_LAST_HOUR)
    salida_stop = en_sesion_europea & (df["close"] < ind["nivel_stop"])
    salida_stop = salida_stop.fillna(False)

    salidas = (salida_temporal | salida_stop).fillna(False)

    return entradas, salidas