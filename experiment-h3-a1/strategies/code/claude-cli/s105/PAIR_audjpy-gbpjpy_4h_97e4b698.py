import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_entrada, umbral_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = (log_a - log_b).dropna()

    media = r.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = r.rolling(window=ventana_z, min_periods=ventana_z).std()
    z = (r - media) / desv

    # dispersion minima: la desviacion actual debe superar su mediana historica
    # (solo con datos ya observados, expanding y con shift(1) para no mirar la barra actual)
    desv_mediana_hist = desv.expanding(min_periods=ventana_z).median().shift(1)

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana_hist"] = desv_mediana_hist
    out["dispersion_ok"] = desv > desv_mediana_hist

    return out.reindex(df_a.index)


def generate_signals(df_a, df_b, ventana_z, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    dispersion_ok = ind["dispersion_ok"].fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_prev = z.shift(1)

    # cruces: entrada en largo del spread cuando z cruza por debajo de -umbral
    # viniendo de un valor superior (z_prev >= -umbral y z_actual < -umbral)
    cruce_abajo = (z_prev >= -umbral_entrada) & (z < -umbral_entrada)
    cruce_arriba = (z_prev <= umbral_entrada) & (z > umbral_entrada)

    cond_entrada_largo = cruce_abajo & dispersion_ok & z.notna() & z_prev.notna()
    cond_entrada_corto = cruce_arriba & dispersion_ok & z.notna() & z_prev.notna()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cond_el = cond_entrada_largo.values
    cond_ec = cond_entrada_corto.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if posicion != 0:
            barras_en_pos += 1
            salir_por_z = (not np.isnan(zi)) and (abs(zi) < umbral_salida)
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_z or salir_por_tiempo:
                if posicion == 1:
                    sl[i] = True
                else:
                    sc[i] = True
                posicion = 0
                barras_en_pos = 0
                # tras salir, no se evalua entrada en la misma barra
                continue

        if posicion == 0:
            if cond_el[i] and not cond_ec[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_ec[i] and not cond_el[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto