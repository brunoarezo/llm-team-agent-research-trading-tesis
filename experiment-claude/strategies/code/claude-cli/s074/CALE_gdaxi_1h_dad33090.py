import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 20, "int"),
    "hold_bars": (1, 6, "int"),
    "max_bars": (4, 16, "int"),
    "incluir_lunes": (0, 1, "int"),
    "incluir_viernes": (0, 1, "int"),
}


def _dias_permitidos(incluir_lunes, incluir_viernes):
    # Núcleo fijo martes(1), miércoles(2), jueves(3).
    dias = {1, 2, 3}
    if incluir_lunes:
        dias.add(0)
    if incluir_viernes:
        dias.add(4)
    return dias


def indicators(df, hora_cierre, hold_bars, max_bars, incluir_lunes, incluir_viernes):
    idx = df.index
    hora = idx.hour
    dow = idx.dayofweek

    dias_permitidos = _dias_permitidos(incluir_lunes, incluir_viernes)
    es_dia_permitido = pd.Series(dow, index=idx).isin(dias_permitidos)
    es_hora_cierre = pd.Series(hora == hora_cierre, index=idx)

    # Marca de "primera barra del día": cambia la fecha de calendario respecto a la barra previa.
    fecha = pd.Series(idx.date, index=idx)
    es_primera_barra_dia = fecha.ne(fecha.shift(1))
    es_primera_barra_dia.iloc[0] = True

    out = pd.DataFrame(index=idx)
    out["hora"] = hora
    out["dow"] = dow
    out["es_dia_permitido"] = es_dia_permitido.astype(int)
    out["es_hora_cierre"] = es_hora_cierre.astype(int)
    out["es_primera_barra_dia"] = es_primera_barra_dia.astype(int)
    return out


def generate_signals(df, hora_cierre, hold_bars, max_bars, incluir_lunes, incluir_viernes):
    ind = indicators(df, hora_cierre, hold_bars, max_bars, incluir_lunes, incluir_viernes)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    es_dia_permitido = ind["es_dia_permitido"].to_numpy().astype(bool)
    es_hora_cierre = ind["es_hora_cierre"].to_numpy().astype(bool)
    es_primera_barra_dia = ind["es_primera_barra_dia"].to_numpy().astype(bool)

    entradas_np = np.zeros(n, dtype=bool)
    salidas_np = np.zeros(n, dtype=bool)

    # Señal de entrada: barra de cierre europeo en día permitido.
    señal_entrada_bruta = es_dia_permitido & es_hora_cierre

    en_posicion = False
    barra_entrada = -1
    reapertura_vista = False
    barra_reapertura = -1

    for i in range(n):
        if not en_posicion:
            if señal_entrada_bruta[i]:
                entradas_np[i] = True
                en_posicion = True
                barra_entrada = i
                reapertura_vista = False
                barra_reapertura = -1
        else:
            # Buscar la reapertura europea del día siguiente (primera barra del día tras la entrada).
            if not reapertura_vista and i > barra_entrada and es_primera_barra_dia[i]:
                reapertura_vista = True
                barra_reapertura = i

            forzar_cierre = (i - barra_entrada) >= max_bars

            salida_programada = (
                reapertura_vista
                and (i - barra_reapertura) >= (hold_bars - 1)
            )

            if salida_programada or forzar_cierre:
                salidas_np[i] = True
                en_posicion = False
                barra_entrada = -1
                reapertura_vista = False
                barra_reapertura = -1

    entries = pd.Series(entradas_np, index=df.index)
    exits = pd.Series(salidas_np, index=df.index)

    return entries, exits