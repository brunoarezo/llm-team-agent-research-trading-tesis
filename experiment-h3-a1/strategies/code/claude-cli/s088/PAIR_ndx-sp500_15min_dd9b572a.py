import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 120, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "n_ancla": (100, 500, "int"),
    "p_disp": (50.0, 90.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _compute_u_z_d(df_a, df_b, ventana, n_ancla, p_disp):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    u = log_a - log_b

    media_u = u.rolling(window=ventana, min_periods=ventana).mean()
    std_u = u.rolling(window=ventana, min_periods=ventana).std()

    z = (u - media_u) / std_u

    dispersion = std_u

    umbral_disp = dispersion.rolling(
        window=n_ancla, min_periods=n_ancla
    ).quantile(p_disp / 100.0)

    return u, media_u, std_u, z, dispersion, umbral_disp


def indicators(df_a, df_b, ventana, umbral_z, n_ancla, p_disp, hold_max):
    u, media_u, std_u, z, dispersion, umbral_disp = _compute_u_z_d(
        df_a, df_b, ventana, n_ancla, p_disp
    )

    filtro_disp = dispersion > umbral_disp

    out = pd.DataFrame(index=df_a.index)
    out["u"] = u
    out["media_u"] = media_u
    out["std_u"] = std_u
    out["z"] = z
    out["dispersion"] = dispersion
    out["umbral_disp"] = umbral_disp
    out["filtro_disp"] = filtro_disp

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, n_ancla, p_disp, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, n_ancla, p_disp, hold_max)

    z = ind["z"]
    filtro_disp = ind["filtro_disp"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filtro_vals = filtro_disp.to_numpy()

    valido = ~np.isnan(z_vals)

    barato = valido & filtro_vals & (z_vals < -umbral_z)
    caro = valido & filtro_vals & (z_vals > umbral_z)

    cruce_cero_up = np.zeros(n, dtype=bool)
    cruce_cero_down = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if not (valido[i] and valido[i - 1]):
            continue
        if z_vals[i - 1] < 0.0 and z_vals[i] >= 0.0:
            cruce_cero_up[i] = True
        if z_vals[i - 1] > 0.0 and z_vals[i] <= 0.0:
            cruce_cero_down[i] = True

    en_posicion_largo = False
    en_posicion_corto = False
    barras_en_pos = 0

    ent_largo = np.zeros(n, dtype=bool)
    sal_largo = np.zeros(n, dtype=bool)
    ent_corto = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion_largo:
            barras_en_pos += 1
            salir = cruce_cero_up[i] or (barras_en_pos >= hold_max)
            if salir:
                sal_largo[i] = True
                en_posicion_largo = False
                barras_en_pos = 0
        elif en_posicion_corto:
            barras_en_pos += 1
            salir = cruce_cero_down[i] or (barras_en_pos >= hold_max)
            if salir:
                sal_corto[i] = True
                en_posicion_corto = False
                barras_en_pos = 0

        if not en_posicion_largo and not en_posicion_corto:
            if barato[i]:
                ent_largo[i] = True
                en_posicion_largo = True
                barras_en_pos = 0
            elif caro[i]:
                ent_corto[i] = True
                en_posicion_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_largo, index=idx)
    salidas_largo = pd.Series(sal_largo, index=idx)
    entradas_corto = pd.Series(ent_corto, index=idx)
    salidas_corto = pd.Series(sal_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto