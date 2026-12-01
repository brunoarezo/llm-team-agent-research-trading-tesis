import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "factor_vol": (1.0, 2.5, "float"),
    "hold_max": (10, 96, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a - log_b
    media = r.rolling(ventana, min_periods=ventana).mean()
    desv = r.rolling(ventana, min_periods=ventana).std()
    z = (r - media) / desv.replace(0, np.nan)
    return r, media, desv, z


def _vol_confirmacion(df_b, ventana, factor_vol):
    m = max(3, ventana // 5)
    ret_b = np.log(df_b["close"]).diff()
    vol_reciente = ret_b.rolling(m, min_periods=m).std()
    vol_mediana_larga = vol_reciente.rolling(200, min_periods=50).median()
    ratio_vol = vol_reciente / vol_mediana_larga.replace(0, np.nan)
    confirma = ratio_vol > factor_vol
    return vol_reciente, vol_mediana_larga, ratio_vol, confirma


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, factor_vol, hold_max):
    r, media, desv, z = _spread_stats(df_a, df_b, ventana)
    vol_reciente, vol_mediana_larga, ratio_vol, confirma = _vol_confirmacion(
        df_b, ventana, factor_vol
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = r
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = z
    out["vol_reciente_b"] = vol_reciente
    out["vol_mediana_larga_b"] = vol_mediana_larga
    out["ratio_vol_b"] = ratio_vol
    out["confirma_purga"] = confirma
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, factor_vol, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, factor_vol, hold_max)
    z = ind["zscore"]
    confirma = ind["confirma_purga"].fillna(False)

    valid = z.notna()

    cond_barato = (z < -umbral_z) & confirma & valid
    cond_caro = (z > umbral_z) & confirma & valid

    cond_cierre_largo = (z >= -umbral_salida) & valid
    cond_cierre_corto = (z <= umbral_salida) & valid

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    cond_barato_arr = cond_barato.to_numpy()
    cond_caro_arr = cond_caro.to_numpy()
    cierre_largo_arr = cond_cierre_largo.to_numpy()
    cierre_corto_arr = cond_cierre_corto.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if cond_barato_arr[i]:
                posicion = 1
                barras_en_pos = 0
                el[i] = True
            elif cond_caro_arr[i]:
                posicion = -1
                barras_en_pos = 0
                ec[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if cierre_largo_arr[i] or barras_en_pos >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cierre_corto_arr[i] or barras_en_pos >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto