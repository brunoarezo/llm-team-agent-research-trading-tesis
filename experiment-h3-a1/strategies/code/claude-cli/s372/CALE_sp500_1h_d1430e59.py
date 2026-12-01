import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ciclo_dias": (10, 20, "int"),
    "ventana_dias": (1, 4, "int"),
    "hold_bars": (1, 6, "float"),
    "offset_inicio": (0, 13, "int"),
}


def _dias_elegibles(index, ciclo_dias, ventana_dias, offset_inicio):
    # Secuencia de días calendario (ordinal) marcando las ventanas de
    # aportación quincenal. Se construye únicamente a partir de la fecha
    # del índice, sin usar información futura.
    dias_ordinal = index.map(lambda ts: ts.normalize().toordinal())
    fase = (dias_ordinal.values.astype(np.int64) - int(offset_inicio)) % int(ciclo_dias)
    elegible = fase < int(ventana_dias)
    return pd.Series(elegible, index=index)


def indicators(df, ciclo_dias, ventana_dias, hold_bars, offset_inicio):
    idx = df.index
    fecha = pd.Series(idx, index=idx).map(lambda ts: ts.normalize())

    es_dia_elegible = _dias_elegibles(idx, ciclo_dias, ventana_dias, offset_inicio)

    # primera barra de la sesion regular: cambia la fecha respecto a la barra anterior
    primera_barra_sesion = fecha != fecha.shift(1)
    primera_barra_sesion.iloc[0] = True

    # punto medio de rango de la barra anterior (siempre con barra previa cerrada)
    punto_medio_prev = ((df["high"] + df["low"]) / 2.0).shift(1)
    close_prev = df["close"].shift(1)
    arranque_debil = close_prev < punto_medio_prev

    # maximo de la sesion previa: ultimo "high" conocido antes de que cambie el dia,
    # propagado hacia adelante solo con datos ya observados (ffill, no bfill)
    cambio_dia = fecha != fecha.shift(1)
    grupo_sesion = cambio_dia.cumsum()
    high_sesion_actual = df.groupby(grupo_sesion)["high"].cummax()
    max_sesion_prev = high_sesion_actual.shift(1).where(~cambio_dia).ffill()
    # al inicio de cada nueva sesion, tomar el ultimo valor conocido de la sesion anterior
    max_sesion_prev_en_apertura = high_sesion_actual.shift(1)
    max_sesion_prev_en_apertura = max_sesion_prev_en_apertura.ffill()

    out = pd.DataFrame(index=idx)
    out["es_dia_elegible"] = es_dia_elegible.astype(float)
    out["primera_barra_sesion"] = primera_barra_sesion.astype(float)
    out["punto_medio_prev"] = punto_medio_prev
    out["close_prev"] = close_prev
    out["arranque_debil"] = arranque_debil.astype(float)
    out["max_sesion_prev"] = max_sesion_prev_en_apertura
    out["grupo_sesion"] = grupo_sesion.astype(float)

    return out


def generate_signals(df, ciclo_dias, ventana_dias, hold_bars, offset_inicio):
    ind = indicators(df, ciclo_dias, ventana_dias, hold_bars, offset_inicio)
    idx = df.index

    condicion_entrada = (
        (ind["es_dia_elegible"] > 0.5)
        & (ind["primera_barra_sesion"] > 0.5)
        & (ind["arranque_debil"] > 0.5)
    )
    condicion_entrada = condicion_entrada.fillna(False)

    entries = condicion_entrada.copy()
    exits = pd.Series(False, index=idx)

    hold_bars_int = max(1, int(round(hold_bars)))
    max_sesion_prev = ind["max_sesion_prev"]

    entry_positions = np.flatnonzero(entries.values)
    n = len(idx)

    for pos in entry_positions:
        nivel_salida = max_sesion_prev.iloc[pos]
        limite = min(pos + hold_bars_int, n - 1)

        salida_anticipada_pos = None
        if not pd.isna(nivel_salida):
            for j in range(pos + 1, limite + 1):
                if df["high"].iloc[j] >= nivel_salida:
                    salida_anticipada_pos = j
                    break

        if salida_anticipada_pos is not None:
            exits.iloc[salida_anticipada_pos] = True
        else:
            exits.iloc[limite] = True

    return entries, exits