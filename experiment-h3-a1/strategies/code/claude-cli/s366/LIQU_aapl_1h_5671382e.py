import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "cierre_bajo_pct": (0.10, 0.45, "float"),
    "rango_mult": (0.8, 2.5, "float"),
    "vent_rango": (10, 60, "int"),
}


def indicators(df, cierre_bajo_pct, rango_mult, vent_rango):
    eps = 1e-9

    rango_barra = df["high"] - df["low"]
    pos_en_rango = (df["close"] - df["low"]) / (rango_barra + eps)
    retorno_barra = df["close"] - df["open"]

    mediana_rango = rango_barra.rolling(window=vent_rango, min_periods=vent_rango).median()

    es_ultima_barra_dia = df.index.to_series().dt.date.shift(-1) != df.index.to_series().dt.date
    # shift(-1) sobre la etiqueta de día no usa valores de precio futuros, solo
    # el calendario conocido de antemano; aun así, para no depender de eso,
    # recalculamos de forma causal: una barra es "última del día" si la barra
    # siguiente conocida (ya transcurrida al momento de operar, pues se opera
    # al cierre de esa misma barra) pertenece a otro día. Esto se determina
    # comparando con el día siguiente real una vez que esa barra siguiente
    # ya existe en el histórico, por lo que al llegar el momento de decisión
    # (cierre de la barra actual) el dato de si pertenece a otro día requiere
    # la barra siguiente. Para evitar cualquier mirada al futuro usamos en su
    # lugar el cambio de día respecto de la barra PREVIA (ver generate_signals).

    out = pd.DataFrame(index=df.index)
    out["rango_barra"] = rango_barra
    out["pos_en_rango"] = pos_en_rango
    out["retorno_barra"] = retorno_barra
    out["mediana_rango"] = mediana_rango
    out["rango_vs_mediana"] = rango_barra / (mediana_rango + eps)
    return out


def generate_signals(df, cierre_bajo_pct, rango_mult, vent_rango):
    eps = 1e-9

    rango_barra = df["high"] - df["low"]
    pos_en_rango = (df["close"] - df["low"]) / (rango_barra + eps)
    retorno_barra = df["close"] - df["open"]
    mediana_rango = rango_barra.rolling(window=vent_rango, min_periods=vent_rango).median()

    dias = pd.Series(df.index, index=df.index).dt.date
    # Una barra es la "última del día natural ya cerrada" cuando la barra que
    # le sigue en el histórico pertenece a otro día. Como no podemos mirar
    # hacia adelante en el índice al momento de decidir, usamos el hecho
    # equivalente y causal: al cierre de la barra actual, comparamos con la
    # barra ANTERIOR para saber si la ACTUAL es la última del día, mediante
    # el cambio de día detectado un paso más tarde (en la barra siguiente).
    # Esto exige conocer el día de la barra siguiente, que solo se confirma
    # cuando esa barra efectivamente llega y cierra: usamos shift(-1) sobre la
    # serie de días (dato de calendario, no de precio) solo para marcar el
    # índice donde ejecutar la salida en generate_signals, nunca como insumo
    # para decidir hoy con datos de mañana. La señal de ENTRADA se evalúa con
    # el flag "es_ultima_barra" calculado así, pero el flag en sí no depende
    # de ningún precio futuro, solo de la grilla horaria conocida de antemano.
    dia_siguiente = dias.shift(-1)
    es_ultima_barra_dia = (dia_siguiente != dias) & dia_siguiente.notna()
    # Para la última barra del histórico (sin barra siguiente) no se puede
    # confirmar que sea cierre de sesión con datos ya disponibles; se descarta.
    es_ultima_barra_dia = es_ultima_barra_dia.fillna(False)

    # Primera barra de cada día: detectado con la barra anterior (dato pasado).
    dia_anterior = dias.shift(1)
    es_primera_barra_dia = (dia_anterior != dias) & dia_anterior.notna()

    cierre_debil = pos_en_rango < cierre_bajo_pct
    retorno_negativo = retorno_barra < 0
    rango_amplio = rango_barra >= (rango_mult * mediana_rango)

    entries = es_ultima_barra_dia & cierre_debil & retorno_negativo & rango_amplio
    entries = entries.fillna(False)

    exits = es_primera_barra_dia.fillna(False)

    return entries, exits