import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debilidad": (0.001, 0.010, "float"),
    "hold_max": (4, 24, "int"),
    "hora_cierre": (14, 20, "int"),
    "hora_apertura": (8, 12, "int"),
}


def _sesion_apertura(df, hora_apertura):
    """Para cada barra, retorno intradía desde la apertura de la sesión de contado
    (barra cuya hora == hora_apertura del mismo día) hasta el close de la barra actual."""
    idx = df.index
    dia = pd.Series(idx.date, index=idx)
    hora = pd.Series(idx.hour, index=idx)

    # marca las barras de apertura de sesión
    es_apertura = hora == hora_apertura

    # precio de apertura de la sesión, propagado hacia adelante dentro del mismo día
    open_sesion = df["open"].where(es_apertura)
    open_sesion = open_sesion.groupby(dia).ffill()
    # si dentro de un día aún no hubo barra de apertura, no hay referencia valida
    return open_sesion


def indicators(df, umbral_debilidad, hold_max, hora_cierre, hora_apertura):
    idx = df.index
    hora = pd.Series(idx.hour, index=idx)
    dia = pd.Series(idx.date, index=idx)

    open_sesion = _sesion_apertura(df, hora_apertura)

    # retorno diurno acumulado desde la apertura de contado hasta el close de la barra actual
    retorno_diurno = (df["close"] - open_sesion) / open_sesion

    es_barra_cierre = (hora == hora_cierre).astype(int)

    # primera barra de la sesión siguiente (apertura de contado del dia habil siguiente)
    es_barra_apertura = (hora == hora_apertura).astype(int)

    out = pd.DataFrame(index=idx)
    out["open_sesion"] = open_sesion
    out["retorno_diurno"] = retorno_diurno
    out["es_barra_cierre"] = es_barra_cierre
    out["es_barra_apertura"] = es_barra_apertura
    out["umbral_debilidad"] = umbral_debilidad
    return out


def generate_signals(df, umbral_debilidad, hold_max, hora_cierre, hora_apertura):
    ind = indicators(df, umbral_debilidad, hold_max, hora_cierre, hora_apertura)

    retorno_diurno = ind["retorno_diurno"]
    es_barra_cierre = ind["es_barra_cierre"].astype(bool)
    es_barra_apertura = ind["es_barra_apertura"].astype(bool)

    condicion_debilidad = retorno_diurno < -umbral_debilidad
    entries_raw = es_barra_cierre & condicion_debilidad & retorno_diurno.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entries_raw_arr = entries_raw.to_numpy()
    apertura_arr = es_barra_apertura.to_numpy()

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = apertura_arr[i] or (barras_en_posicion >= hold_max)
            if salir:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
            continue

        if entries_raw_arr[i]:
            entries[i] = True
            en_posicion = True
            barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits