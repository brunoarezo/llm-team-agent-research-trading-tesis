import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_cierre": (0.5, 0.95, "float"),
    "retorno_min": (-0.01, 0.01, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, pos_cierre, retorno_min, hold_bars):
    # Agrupamos por dia natural (sesion europea). Todas las operaciones son
    # acumulativas dentro de cada dia (transform('first'), cummax, cummin,
    # cumcount), es decir usan exclusivamente barras iguales o anteriores a
    # la actual dentro de esa misma sesion: nunca miran barras futuras.
    day = df.index.normalize()
    grp = df.groupby(day)

    apertura_sesion = grp["open"].transform("first")
    max_sesion = grp["high"].cummax()
    min_sesion = grp["low"].cummin()

    rango = max_sesion - min_sesion
    pos_en_rango = (df["close"] - min_sesion) / rango.replace(0.0, np.nan)

    retorno_sesion = df["close"] / apertura_sesion - 1.0

    # Ultima barra de cada sesion: la que cierra el ranking descendente de
    # posicion dentro del grupo (cumcount desde el final == 0). En ese punto
    # max_sesion/min_sesion ya coinciden con el maximo/minimo de la sesion
    # completa, por lo que no se usa informacion posterior a esa barra.
    ultima_barra_sesion = (grp.cumcount(ascending=False) == 0).astype(float)

    out = pd.DataFrame(index=df.index)
    out["apertura_sesion"] = apertura_sesion
    out["max_sesion"] = max_sesion
    out["min_sesion"] = min_sesion
    out["pos_en_rango"] = pos_en_rango
    out["retorno_sesion"] = retorno_sesion
    out["ultima_barra_sesion"] = ultima_barra_sesion
    return out


def generate_signals(df, pos_cierre, retorno_min, hold_bars):
    ind = indicators(df, pos_cierre, retorno_min, hold_bars)

    es_ultima = ind["ultima_barra_sesion"] > 0.5
    condicion_rango = ind["pos_en_rango"] > pos_cierre
    condicion_retorno = ind["retorno_sesion"] > retorno_min

    entries = es_ultima & condicion_rango & condicion_retorno
    entries = entries.fillna(False).astype(bool)

    # Salida: la barra hold_bars posterior a la reapertura del dia siguiente.
    # Como las entradas solo se disparan en la ultima barra de cada sesion,
    # la fila inmediatamente siguiente en el dataframe es, por construccion,
    # la barra de reapertura de la sesion siguiente. Por tanto basta con
    # desplazar la propia serie de entradas hacia adelante en el tiempo
    # (shift positivo => solo usa informacion pasada respecto a la barra de
    # salida) para marcar el cierre de operacion 1 + hold_bars barras despues
    # de la entrada.
    exits = entries.shift(1 + hold_bars, fill_value=False)
    exits = exits.fillna(False).astype(bool)

    return entries, exits