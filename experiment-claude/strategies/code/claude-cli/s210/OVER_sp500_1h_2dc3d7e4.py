import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (19, 22, "int"),      # hora UTC del cierre de contado NYSE (20 en horario de verano, 21 en invierno)
    "hora_apertura": (13, 15, "int"),    # hora UTC de la apertura de contado NYSE (13-14 verano, 14 invierno)
    "cierre_alto": (0.3, 0.7, "float"),  # umbral de posicion del cierre dentro del rango de sesion
    "hold_max": (24, 72, "int"),         # barras maximas de espera antes de forzar la salida
}


def _sesion_stats(df, hora_apertura, hora_cierre):
    """Calcula, de forma causal, el minimo y maximo acumulados de la sesion
    de contado (entre hora_apertura y hora_cierre) para cada barra, y la
    posicion del cierre dentro de ese rango."""
    hour = df.index.hour
    fecha = df.index.normalize()

    en_sesion = (hour >= hora_apertura) & (hour <= hora_cierre)

    low_sesion = df["low"].where(en_sesion)
    high_sesion = df["high"].where(en_sesion)

    # cummin/cummax agrupados por fecha: solo usan barras ya cerradas de la
    # misma sesion (las barras fuera de sesion quedan en NaN, sin afectar
    # el acumulado de las que si pertenecen a la sesion).
    session_min = low_sesion.groupby(fecha).cummin()
    session_max = high_sesion.groupby(fecha).cummax()

    rango = session_max - session_min
    rango_valido = rango.replace(0.0, np.nan)
    pos = (df["close"] - session_min) / rango_valido

    return pd.Series(hour, index=df.index, name="hour"), en_sesion, session_min, session_max, pos


def indicators(df, hora_cierre, hora_apertura, cierre_alto, hold_max):
    hour, en_sesion, session_min, session_max, pos = _sesion_stats(df, hora_apertura, hora_cierre)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["en_sesion"] = en_sesion.astype(float)
    out["session_min"] = session_min
    out["session_max"] = session_max
    out["pos_cierre_en_rango"] = pos
    return out


def generate_signals(df, hora_cierre, hora_apertura, cierre_alto, hold_max):
    ind = indicators(df, hora_cierre, hora_apertura, cierre_alto, hold_max)

    es_barra_cierre = ind["hour"] == hora_cierre
    es_barra_apertura = ind["hour"] == hora_apertura

    entradas = es_barra_cierre & (ind["pos_cierre_en_rango"] > cierre_alto)
    entradas = entradas.fillna(False)

    # salida "normal": cierre de la primera barra de la sesion de contado
    # siguiente (hora_apertura).
    salida_normal = es_barra_apertura.fillna(False)

    # salvaguarda causal: si tras hold_max barras desde la entrada no ha
    # aparecido esa barra de apertura (festivo/interrupcion), se fuerza la
    # salida en la primera barra disponible a partir de ese punto.
    grupo_entrada = entradas.cumsum()
    barras_desde_entrada = df.groupby(grupo_entrada).cumcount()
    salida_forzada = (barras_desde_entrada >= hold_max) & (grupo_entrada > 0)

    salidas = (salida_normal | salida_forzada).fillna(False)

    entradas = entradas.astype(bool)
    salidas = salidas.astype(bool)

    return entradas, salidas