import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _r_norm(close, ventana):
    log_close = np.log(close)
    media = log_close.rolling(ventana).mean()
    std = log_close.rolling(ventana).std()
    return (log_close - media) / std


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    r_a = _r_norm(df_a["close"], ventana)
    r_b = _r_norm(df_b["close"], ventana)
    d = r_a - r_b

    barra_sesion = pd.Series(np.arange(len(df_a)), index=df_a.index)
    dia = pd.Series(df_a.index.date, index=df_a.index)
    primera_barra = dia != dia.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["abs_d"] = d.abs()
    out["primera_barra_sesion"] = primera_barra
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max)
    d = ind["d"]
    abs_d = ind["abs_d"]
    primera_barra = ind["primera_barra_sesion"]

    valido = d.notna() & (~primera_barra)

    entradas_largo = valido & (d < -z_entrada)
    entradas_corto = valido & (d > z_entrada)

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index
    d_vals = d.values
    abs_d_vals = abs_d.values
    primera_vals = primera_barra.values
    entr_largo_vals = entradas_largo.values
    entr_corto_vals = entradas_corto.values
    sal_largo = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)
    ent_largo_final = np.zeros(n, dtype=bool)
    ent_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        dv = d_vals[i]
        adv = abs_d_vals[i]
        es_primera = primera_vals[i]
        valido_i = not np.isnan(dv) and not es_primera

        if en_largo:
            barras_en_pos += 1
            salir = (
                (not np.isnan(adv) and adv < z_salida)
                or barras_en_pos >= hold_max
                or (not np.isnan(adv) and adv > z_stop)
                or es_primera
            )
            if salir:
                sal_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = (
                (not np.isnan(adv) and adv < z_salida)
                or barras_en_pos >= hold_max
                or (not np.isnan(adv) and adv > z_stop)
                or es_primera
            )
            if salir:
                sal_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto and valido_i:
            if entr_largo_vals[i]:
                ent_largo_final[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entr_corto_vals[i]:
                ent_corto_final[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_largo_final, index=idx)
    entradas_corto = pd.Series(ent_corto_final, index=idx)
    salidas_largo = pd.Series(sal_largo, index=idx)
    salidas_corto = pd.Series(sal_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto