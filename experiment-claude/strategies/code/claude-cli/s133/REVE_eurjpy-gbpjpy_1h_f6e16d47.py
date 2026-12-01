import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _sesion_valida(index):
    horas = index.hour
    return (horas >= 7) & (horas <= 16)


def indicators(df_a, df_b, lookback, z_entrada, z_stop, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(lookback, min_periods=lookback).mean()
    desv = spread.rolling(lookback, min_periods=lookback).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    sesion_ok = pd.Series(_sesion_valida(idx), index=idx)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "sesion_ok": sesion_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_entrada, z_stop, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entrada, z_stop, hold_max)
    z = ind["z"]
    sesion_ok = ind["sesion_ok"]

    valido = z.notna()

    entradas_largo = (z < -z_entrada) & sesion_ok & valido
    entradas_corto = (z > z_entrada) & sesion_ok & valido

    z_prev = z.shift(1)
    cruce_cero = valido & z_prev.notna() & (np.sign(z_prev) != np.sign(z)) & (np.sign(z_prev) != 0)

    stop_estructural = valido & (z.abs() > z_stop)

    n = len(ind)
    salidas_largo = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values
    cruce_vals = cruce_cero.values
    stop_vals = stop_estructural.values

    sal_largo = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)
    ent_largo_final = np.zeros(n, dtype=bool)
    ent_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if cruce_vals[i] or stop_vals[i] or barras_en_pos >= hold_max:
                sal_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cruce_vals[i] or stop_vals[i] or barras_en_pos >= hold_max:
                sal_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                ent_largo_final[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                ent_corto_final[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_largo_final, index=ind.index)
    entradas_corto = pd.Series(ent_corto_final, index=ind.index)
    salidas_largo = pd.Series(sal_largo, index=ind.index)
    salidas_corto = pd.Series(sal_corto, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto