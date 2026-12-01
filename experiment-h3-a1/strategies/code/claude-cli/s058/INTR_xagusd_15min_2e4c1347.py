import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (12, 16, "int"),
    "hora_fin": (18, 22, "int"),
    "periodo_ruptura": (6, 12, "int"),
    "hold_bars": (8, 20, "int"),
}


def indicators(df, hora_inicio, hora_fin, periodo_ruptura, hold_bars):
    hour = df.index.hour

    en_ventana = (hour >= hora_inicio) & (hour < hora_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    dia = df.index.normalize()
    grupo_sesion = (en_ventana != en_ventana.shift(1)).cumsum()
    grupo_sesion = pd.Series(np.where(en_ventana, grupo_sesion, np.nan), index=df.index)

    close_ventana = df["close"].where(en_ventana)
    primer_close = close_ventana.groupby(grupo_sesion).transform("first")
    retorno_sesion = (close_ventana / primer_close) - 1.0

    max_prev = df["close"].rolling(window=periodo_ruptura, min_periods=periodo_ruptura).max().shift(1)

    ruptura = df["close"] > max_prev

    out = pd.DataFrame(index=df.index)
    out["en_ventana"] = en_ventana.astype(float)
    out["retorno_sesion"] = retorno_sesion
    out["max_prev"] = max_prev
    out["ruptura"] = ruptura.astype(float)
    out["grupo_sesion"] = grupo_sesion
    return out


def generate_signals(df, hora_inicio, hora_fin, periodo_ruptura, hold_bars):
    ind = indicators(df, hora_inicio, hora_fin, periodo_ruptura, hold_bars)

    en_ventana = ind["en_ventana"].astype(bool)
    retorno_positivo = ind["retorno_sesion"] > 0
    ruptura = ind["ruptura"].astype(bool)

    condicion_entrada = en_ventana & retorno_positivo & ruptura
    condicion_entrada = condicion_entrada.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ventana_termina = en_ventana & (~en_ventana.shift(-1).fillna(False).infer_objects(copy=False))
    # No usar shift(-1): recalculamos el fin de ventana solo con datos ya conocidos
    # comparando la hora actual con hora_fin de forma causal (barra ya cerrada).
    hour = df.index.hour
    cierre_ventana_actual = en_ventana & (hour == (hora_fin - 1) if False else en_ventana)

    en_posicion = False
    barras_restantes = 0

    en_ventana_arr = en_ventana.to_numpy()
    condicion_arr = condicion_entrada.to_numpy()
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_restantes -= 1
            salida_por_tiempo = barras_restantes <= 0
            salida_por_ventana = not en_ventana_arr[i]
            if salida_por_tiempo or salida_por_ventana:
                exits_arr[i] = True
                en_posicion = False
                barras_restantes = 0
                continue

        if (not en_posicion) and condicion_arr[i]:
            entries_arr[i] = True
            en_posicion = True
            barras_restantes = hold_bars

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits