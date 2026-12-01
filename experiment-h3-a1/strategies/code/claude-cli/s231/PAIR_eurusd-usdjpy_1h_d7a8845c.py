import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "max_hold_bars": (5, 100, "int"),
}


def _session_mask(index):
    hora = index.hour
    return (hora >= 12) & (hora < 16)


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) + np.log(close_b)
    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desv = spread.rolling(window=lookback, min_periods=lookback).std(ddof=0)
    z = (spread - media) / desv

    en_ventana = pd.Series(_session_mask(spread.index), index=spread.index)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_ventana"] = en_ventana
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold_bars):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold_bars)
    z = ind["z"]
    en_ventana = ind["en_ventana"]

    valido = z.notna()

    entradas_largo = valido & en_ventana & (z < -z_entry)
    entradas_corto = valido & en_ventana & (z > z_entry)

    # Aseguramos exclusividad (no deberían solaparse, pero por seguridad)
    solapadas = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapadas
    entradas_corto = entradas_corto & ~solapadas

    salida_por_z = valido & (z.abs() < z_exit)

    # Salida por tiempo: contamos barras en posición desde la última entrada,
    # de forma vectorizada y sin usar información futura.
    n = len(z)
    idx = z.index

    entra_largo_arr = entradas_largo.to_numpy()
    entra_corto_arr = entradas_corto.to_numpy()
    sale_z_arr = salida_por_z.fillna(False).to_numpy()

    salida_largo = np.zeros(n, dtype=bool)
    salida_corto = np.zeros(n, dtype=bool)

    en_pos_largo = False
    en_pos_corto = False
    barras_en_pos = 0

    for i in range(n):
        # Procesar salida de la barra actual según el estado que traíamos
        if en_pos_largo:
            barras_en_pos += 1
            if sale_z_arr[i] or barras_en_pos >= max_hold_bars:
                salida_largo[i] = True
                en_pos_largo = False
                barras_en_pos = 0
        elif en_pos_corto:
            barras_en_pos += 1
            if sale_z_arr[i] or barras_en_pos >= max_hold_bars:
                salida_corto[i] = True
                en_pos_corto = False
                barras_en_pos = 0

        # Procesar nueva entrada en esta misma barra (si no seguimos en posición)
        if not en_pos_largo and not en_pos_corto:
            if entra_largo_arr[i]:
                en_pos_largo = True
                barras_en_pos = 0
            elif entra_corto_arr[i]:
                en_pos_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(salida_largo, index=idx)
    salidas_corto = pd.Series(salida_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto