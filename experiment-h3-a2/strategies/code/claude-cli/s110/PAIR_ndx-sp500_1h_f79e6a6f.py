import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana_larga": (100, 400, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "impulso_n": (2, 20, "int"),
    "hold_max": (10, 150, "int"),
}

# Fracción fija (no ajustable) del residuo que debe explicar el impulso reciente.
_FRAC_RECIENTE = 0.5


def _alinear(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    return df_a.loc[idx], df_b.loc[idx], idx


def indicators(df_a, df_b, ventana_larga, umbral_z=None, z_entrada=None, z_salida=None,
               impulso_n=None, hold_max=None):
    # Firma flexible no permitida por contrato: se define abajo la versión real.
    raise NotImplementedError


def indicators(df_a, df_b, ventana_larga, z_entrada, z_salida, impulso_n, hold_max):
    a, b, idx = _alinear(df_a, df_b)

    close_a = a["close"].astype(float)
    close_b = b["close"].astype(float)

    r = np.log(close_a) - np.log(close_b)

    min_p = max(2, ventana_larga // 2)
    base = r.rolling(window=ventana_larga, min_periods=min_p).mean()
    d = r - base

    sigma = d.rolling(window=ventana_larga, min_periods=min_p).std(ddof=0)
    sigma_safe = sigma.replace(0.0, np.nan)
    z = d / sigma_safe

    r_prev = r.shift(impulso_n)
    delta_r = r - r_prev

    signo_igual = np.sign(delta_r) == np.sign(d)
    aporte_suficiente = delta_r.abs() >= (_FRAC_RECIENTE * d.abs())
    filtro_reciente = (signo_igual & aporte_suficiente).astype(float)

    out = pd.DataFrame(
        {
            "r": r,
            "base": base,
            "d": d,
            "sigma": sigma,
            "z": z,
            "delta_r": delta_r,
            "filtro_reciente": filtro_reciente,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana_larga, z_entrada, z_salida, impulso_n, hold_max):
    ind = indicators(df_a, df_b, ventana_larga, z_entrada, z_salida, impulso_n, hold_max)

    z = ind["z"]
    d = ind["d"]
    delta_r = ind["delta_r"]

    filtro = (np.sign(delta_r) == np.sign(d)) & (delta_r.abs() >= (_FRAC_RECIENTE * d.abs()))
    filtro = filtro.fillna(False)

    valido = z.notna() & d.notna()

    raw_long_entry = valido & filtro & (z < -z_entrada)
    raw_short_entry = valido & filtro & (z > z_entrada)

    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    long_entry_vals = raw_long_entry.values
    short_entry_vals = raw_short_entry.values
    valido_vals = valido.values

    position = 0
    bars_in_pos = 0

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]

        if position == 0:
            if long_entry_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif short_entry_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salir = (abs(zi) <= z_salida) or (bars_in_pos >= hold_max)
            if position == 1 and salir:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and salir:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto