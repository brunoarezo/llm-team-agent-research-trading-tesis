import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "barras_max": (10, 150, "int"),
}


def _residuo(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    return log_a - log_b


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, barras_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    residuo = _residuo(df_a, df_b)

    media = residuo.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = residuo.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (residuo - media) / desviacion.replace(0, np.nan)

    # Rango verdadero (ATR-like) del residuo: usamos |variacion| barra a barra
    # como proxy de rango, ya que el residuo no tiene high/low propios.
    variacion_abs = residuo.diff().abs()
    ventana_corta = max(2, ventana // 4)
    rango_medio = variacion_abs.rolling(window=ventana_corta, min_periods=ventana_corta).mean()

    # Mediana historica del rango medio, calculada solo con datos pasados
    # (expanding, sin mirar el futuro) para no usar estadisticos de toda la serie.
    mediana_rango_hist = rango_medio.expanding(min_periods=ventana).median()

    filtro_rango = rango_medio > mediana_rango_hist

    out = pd.DataFrame(index=idx)
    out["residuo"] = residuo
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["rango_medio"] = rango_medio
    out["mediana_rango_hist"] = mediana_rango_hist
    out["filtro_rango"] = filtro_rango
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, barras_max)
    idx = ind.index

    z = ind["z"]
    filtro_rango = ind["filtro_rango"].fillna(False)

    valido = z.notna() & ind["media"].notna() & ind["desviacion"].notna()

    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    cond_entrada_largo = valido & filtro_rango & (z < -umbral_z)
    cond_entrada_corto = valido & filtro_rango & (z > umbral_z)
    cond_salida_z = valido & (z.abs() < umbral_salida_z)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.to_numpy()
    cond_entrada_largo_vals = cond_entrada_largo.to_numpy()
    cond_entrada_corto_vals = cond_entrada_corto.to_numpy()
    cond_salida_z_vals = cond_salida_z.to_numpy()
    valido_vals = valido.to_numpy()

    el = np.zeros(len(idx), dtype=bool)
    sl = np.zeros(len(idx), dtype=bool)
    ec = np.zeros(len(idx), dtype=bool)
    sc = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not valido_vals[i]:
            if en_largo:
                barras_en_pos += 1
            elif en_corto:
                barras_en_pos += 1
            continue

        if en_largo:
            barras_en_pos += 1
            if cond_salida_z_vals[i] or barras_en_pos >= barras_max:
                sl[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cond_salida_z_vals[i] or barras_en_pos >= barras_max:
                sc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if cond_entrada_largo_vals[i]:
                el[i] = True
                en_largo = True
                barras_en_pos = 0
            elif cond_entrada_corto_vals[i]:
                ec[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto