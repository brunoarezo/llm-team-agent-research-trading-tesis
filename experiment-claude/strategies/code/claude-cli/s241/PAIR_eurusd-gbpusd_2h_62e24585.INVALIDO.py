import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "n_act": (5, 60, "int"),
    "n_med": (20, 150, "int"),
    "ratio_act": (1.1, 3.0, "float"),
}


def _actividad_normalizada(df, n_act, n_med):
    tics = df["volume"].astype(float)
    actividad = tics.rolling(n_act, min_periods=n_act).sum()
    mediana = tics.rolling(n_med, min_periods=n_med).median()
    return actividad / mediana


def indicators(df_a, df_b, n_z, umbral_z, n_act, n_med, ratio_act):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    media = s.rolling(n_z, min_periods=n_z).mean()
    desv = s.rolling(n_z, min_periods=n_z).std()
    z = (s - media) / desv

    a_a = _actividad_normalizada(df_a, n_act, n_med)
    a_b = _actividad_normalizada(df_b, n_act, n_med)

    ratio_b_sobre_a = a_b / a_a
    ratio_a_sobre_b = a_a / a_b

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["actividad_a"] = a_a
    out["actividad_b"] = a_b
    out["ratio_b_sobre_a"] = ratio_b_sobre_a
    out["ratio_a_sobre_b"] = ratio_a_sobre_b
    return out


def generate_signals(df_a, df_b, n_z, umbral_z, n_act, n_med, ratio_act):
    ind = indicators(df_a, df_b, n_z, umbral_z, n_act, n_med, ratio_act)
    z = ind["z"]

    # Spread barato: comprar A (eurusd) / vender B (gbpusd) -> largo el spread.
    # Requiere que el flujo concentrado haya estado en B (la pata que se movió de más).
    entradas_largo = (z < -umbral_z) & (ind["ratio_b_sobre_a"] > ratio_act)

    # Spread caro: vender A / comprar B -> corto el spread.
    # Requiere que el flujo concentrado haya estado en A.
    entradas_corto = (z > umbral_z) & (ind["ratio_a_sobre_b"] > ratio_act)

    valido = z.notna() & ind["ratio_b_sobre_a"].notna() & ind["ratio_a_sobre_b"].notna()
    entradas_largo = entradas_largo & valido
    entradas_corto = entradas_corto & valido

    # En el caso improbable de coincidencia exacta, prioridad nula (se excluyen mutuamente).
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    z_prev = z.shift(1)

    # Salida de largo: z cruza cero hacia arriba (reversión completada).
    salidas_largo = (z_prev < 0) & (z >= 0)

    # Salida de corto: z cruza cero hacia abajo.
    salidas_corto = (z_prev > 0) & (z <= 0)

    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto