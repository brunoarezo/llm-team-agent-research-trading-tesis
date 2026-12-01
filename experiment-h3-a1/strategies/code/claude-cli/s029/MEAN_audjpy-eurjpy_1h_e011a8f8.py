import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 240, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.2, 1.0, "float"),
    "stop_z": (2.5, 5.0, "float"),
    "reg_mult": (1.3, 3.0, "float"),
}


def _spread_and_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b
    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std()
    z = (s - media) / desv
    return s, media, desv, z


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, reg_mult):
    s, media, desv, z = _spread_and_zscore(df_a, df_b, ventana)

    desv_mediana_larga = desv.rolling(500, min_periods=100).median()
    regimen_ok = desv <= (reg_mult * desv_mediana_larga)

    hora = pd.Series(s.index.hour, index=s.index)
    en_ventana_horaria = (hora >= 0) & (hora < 4)

    z_prev = z.shift(1)
    z_creciente = z > z_prev
    z_decreciente = z < z_prev

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = z
    out["z_prev"] = z_prev
    out["desv_mediana_larga"] = desv_mediana_larga
    out["regimen_ok"] = regimen_ok
    out["en_ventana_horaria"] = en_ventana_horaria
    out["z_creciente"] = z_creciente
    out["z_decreciente"] = z_decreciente

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, reg_mult):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, reg_mult)

    z = ind["zscore"]
    z_prev = ind["z_prev"]
    regimen_ok = ind["regimen_ok"].fillna(False)
    en_ventana = ind["en_ventana_horaria"]

    valido = z.notna() & z_prev.notna()

    hora = pd.Series(z.index.hour, index=z.index)
    minuto = pd.Series(z.index.minute, index=z.index)
    es_cierre_10cet = (hora == 10) & (minuto == 0)

    # Divergencia dejando de ampliarse: para el lado barato el z (negativo)
    # deja de bajar (z_actual > z_previo); para el lado caro, deja de subir.
    entradas_largo = (
        valido
        & regimen_ok
        & en_ventana
        & (z < -entry_z)
        & (z > z_prev)
    )

    entradas_corto = (
        valido
        & regimen_ok
        & en_ventana
        & (z > entry_z)
        & (z < z_prev)
    )

    # Exclusividad estricta entre señales de entrada
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = valido & (
        (z.abs() < exit_z) | (z < -stop_z) | es_cierre_10cet
    )

    salidas_corto = valido & (
        (z.abs() < exit_z) | (z > stop_z) | es_cierre_10cet
    )

    entradas_largo = entradas_largo.reindex(z.index, fill_value=False)
    salidas_largo = salidas_largo.reindex(z.index, fill_value=False)
    entradas_corto = entradas_corto.reindex(z.index, fill_value=False)
    salidas_corto = salidas_corto.reindex(z.index, fill_value=False)

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto