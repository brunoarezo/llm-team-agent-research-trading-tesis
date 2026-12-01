import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (14, 20, "int"),
    "umbral_cierre_bajo": (0.10, 0.45, "float"),
    "mult_volumen": (1.1, 3.0, "float"),
    "hold_bars": (1, 6, "int"),
    "ventana_volumen": (50, 150, "int"),
}


def indicators(df, hora_entrada, umbral_cierre_bajo, mult_volumen, hold_bars, ventana_volumen):
    epsilon = 1e-9

    rango = df["high"] - df["low"]
    pos_cierre = (df["close"] - df["low"]) / (rango + epsilon)

    vol_medio = df["volume"].rolling(window=ventana_volumen, min_periods=ventana_volumen).mean()
    ratio_volumen = df["volume"] / (vol_medio + epsilon)

    hora_idx = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["pos_cierre"] = pos_cierre
    out["vol_medio"] = vol_medio
    out["ratio_volumen"] = ratio_volumen
    out["hora_idx"] = hora_idx
    return out


def generate_signals(df, hora_entrada, umbral_cierre_bajo, mult_volumen, hold_bars, ventana_volumen):
    ind = indicators(df, hora_entrada, umbral_cierre_bajo, mult_volumen, hold_bars, ventana_volumen)

    # Condición materializada sobre la barra ANTERIOR (ya cerrada), desplazada una barra.
    cierre_bajo_prev = ind["pos_cierre"].shift(1) < umbral_cierre_bajo
    volumen_alto_prev = ind["ratio_volumen"].shift(1) > mult_volumen
    condicion_prev = cierre_bajo_prev & volumen_alto_prev

    es_hora_entrada = ind["hora_idx"] == hora_entrada

    entries = (condicion_prev & es_hora_entrada).fillna(False)

    # Fecha de sesión (día calendario) para saber cuántas barras quedan de sesión regular.
    fecha_sesion = pd.Series(df.index.date, index=df.index)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        sesion_actual = fecha_sesion.iloc[pos]
        # Buscar la última barra de la misma sesión (día) a partir de pos.
        limite = pos
        for j in range(pos, n):
            if fecha_sesion.iloc[j] == sesion_actual:
                limite = j
            else:
                break

        salida_deseada = pos + hold_bars
        salida_pos = min(salida_deseada, limite)

        if salida_pos < n:
            exits.iloc[salida_pos] = True

    return entries, exits