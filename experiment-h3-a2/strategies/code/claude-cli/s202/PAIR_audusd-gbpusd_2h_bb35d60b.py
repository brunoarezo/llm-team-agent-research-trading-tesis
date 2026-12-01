import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "ventana_disp": (100, 400, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, ventana_disp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_ratio - media) / desv

    desv_mediana = desv.rolling(window=ventana_disp, min_periods=ventana_disp).median()
    filtro_dispersion = desv > desv_mediana

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desv": desv,
            "zscore": zscore,
            "desv_mediana": desv_mediana,
            "filtro_dispersion": filtro_dispersion,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, ventana_disp, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, ventana_disp, hold_max)
    zscore = ind["zscore"]
    filtro = ind["filtro_dispersion"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valido = zscore.notna() & filtro.notna()

    cond_entra_largo = valido & filtro & (zscore < -umbral_z)
    cond_entra_corto = valido & filtro & (zscore > umbral_z)
    cond_cruce_cero_arriba = (zscore >= 0)
    cond_cruce_cero_abajo = (zscore <= 0)

    z_vals = zscore.to_numpy()
    filtro_vals = filtro.to_numpy(dtype=bool)
    valido_vals = valido.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        z = z_vals[i]
        es_valido = valido_vals[i]
        disp_ok = filtro_vals[i] if es_valido else False

        if posicion == 1:
            barras_en_pos += 1
            if (es_valido and z >= 0) or barras_en_pos >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if (es_valido and z <= 0) or barras_en_pos >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0 and es_valido and disp_ok:
            if z < -umbral_z:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif z > umbral_z:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto