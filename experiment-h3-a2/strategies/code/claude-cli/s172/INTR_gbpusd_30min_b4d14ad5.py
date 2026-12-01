import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (6, 10, "int"),
    "hora_entrada": (11, 15, "int"),
    "hora_salida": (14, 19, "int"),
    "ret_umbral": (-0.006, 0.001, "float"),
    "hold_max": (2, 20, "int"),
}


def _ventana_matinal(df, hora_inicio):
    """
    Retorno acumulado de la ventana matinal londinense YA CERRADA para cada
    barra: desde el open de la barra de 'hora_inicio' del mismo dia hasta el
    close de la barra INMEDIATAMENTE ANTERIOR a la barra actual (nunca el
    close de la barra actual). Solo usa informacion pasada.
    """
    idx = df.index
    fecha = idx.normalize()
    hora = idx.hour

    fecha_ser = pd.Series(fecha, index=idx)
    fecha_prev = fecha_ser.shift(1)
    misma_fecha_prev = (fecha_prev == fecha_ser).fillna(False)

    close_prev = df["close"].shift(1)
    close_prev = close_prev.where(misma_fecha_prev)

    open_inicio_puntual = df["open"].where(hora == hora_inicio)
    open_inicio = open_inicio_puntual.groupby(fecha).ffill()

    ret_manana = close_prev / open_inicio - 1.0
    return ret_manana, open_inicio, close_prev


def indicators(df, hora_inicio, hora_entrada, hora_salida, ret_umbral, hold_max):
    ret_manana, open_inicio, close_prev = _ventana_matinal(df, hora_inicio)

    out = pd.DataFrame(index=df.index)
    out["open_inicio_sesion"] = open_inicio
    out["close_previo"] = close_prev
    out["ret_ventana_matinal"] = ret_manana
    out["hora"] = df.index.hour.astype(float)
    # umbral y horas de referencia expuestos como constantes para trazabilidad
    out["ret_umbral"] = float(ret_umbral)
    out["hora_entrada_ref"] = float(hora_entrada)
    out["hora_salida_ref"] = float(hora_salida)
    return out


def generate_signals(df, hora_inicio, hora_entrada, hora_salida, ret_umbral, hold_max):
    ind = indicators(df, hora_inicio, hora_entrada, hora_salida, ret_umbral, hold_max)
    hora = df.index.hour

    es_barra_entrada = (hora == hora_entrada)
    condicion_debilidad = ind["ret_ventana_matinal"] < ret_umbral
    entries = (es_barra_entrada & condicion_debilidad).fillna(False)

    n = len(df)
    idx_arr = np.arange(n)
    entrada_idx = pd.Series(
        np.where(entries.values, idx_arr, np.nan), index=df.index
    ).ffill()
    barras_desde_entrada = idx_arr - entrada_idx.values

    salida_por_hora = (hora == hora_salida)
    salida_por_tiempo = (barras_desde_entrada == hold_max)

    exits = pd.Series(salida_por_hora | salida_por_tiempo, index=df.index)
    exits = exits.fillna(False)
    # nunca cerrar en la misma barra en que se abre
    exits = exits & ~entries

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits