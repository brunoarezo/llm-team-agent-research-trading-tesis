import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ventana": (8, 20, "int"),
    "umbral_entrada": (0.50, 0.80, "float"),
    "hold_max": (8, 24, "int"),
}


def indicators(df, n_ventana, umbral_entrada, hold_max):
    low = df["low"]
    low_prev = low.shift(1)

    b = (low >= low_prev).astype(float)
    b.iloc[0] = 0.0
    b = b.fillna(0.0)

    cuota = b.rolling(window=n_ventana, min_periods=n_ventana).sum() / n_ventana

    out = pd.DataFrame(index=df.index)
    out["b"] = b
    out["cuota"] = cuota
    return out


def generate_signals(df, n_ventana, umbral_entrada, hold_max):
    ind = indicators(df, n_ventana, umbral_entrada, hold_max)
    cuota = ind["cuota"]

    n = len(df)
    hora = df.index.hour

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    umbral_salida = 0.40

    posicion_abierta = False
    barras_desde_entrada = 0
    pendiente_cierre = False

    cuota_vals = cuota.to_numpy()
    hora_vals = hora.to_numpy()

    for i in range(n):
        c = cuota_vals[i]
        h = hora_vals[i]

        if posicion_abierta:
            barras_desde_entrada += 1

            if not pendiente_cierre:
                condicion_cuota = (not np.isnan(c)) and (c <= umbral_salida)
                condicion_hold = barras_desde_entrada >= hold_max
                if condicion_cuota or condicion_hold:
                    pendiente_cierre = True

            if pendiente_cierre:
                if h != 0:
                    exits.iloc[i] = True
                    posicion_abierta = False
                    pendiente_cierre = False
                    barras_desde_entrada = 0
                    continue

        if (not posicion_abierta) and (not np.isnan(c)):
            if c >= umbral_entrada and h != 0:
                entries.iloc[i] = True
                posicion_abierta = True
                barras_desde_entrada = 0
                pendiente_cierre = False

    return entries, exits