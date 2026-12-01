import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (40, 250, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "vol_min": (0.6, 1.4, "float"),
    "hold_max": (12, 90, "int"),
}


def _log_spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv.replace(0.0, np.nan)

    # Volatilidad realizada del spread (variación barra a barra) sobre la
    # misma ventana, comparada con su mediana histórica (expandiendo, solo
    # con datos ya vistos).
    ret_spread = spread.diff()
    vol_realizada = ret_spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    vol_mediana_hist = vol_realizada.expanding(min_periods=ventana).median()
    vol_ratio = vol_realizada / vol_mediana_hist.replace(0.0, np.nan)

    return spread, media, desv, z, vol_realizada, vol_mediana_hist, vol_ratio


def indicators(df_a, df_b, ventana, z_entrada, vol_min, hold_max):
    (
        spread,
        media,
        desv,
        z,
        vol_realizada,
        vol_mediana_hist,
        vol_ratio,
    ) = _log_spread_stats(df_a, df_b, ventana)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "vol_realizada": vol_realizada,
            "vol_mediana_hist": vol_mediana_hist,
            "vol_ratio": vol_ratio,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, vol_min, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, vol_min, hold_max)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valido = z.notna() & vol_ratio.notna()
    filtro_vol = vol_ratio >= vol_min

    cond_barato = valido & filtro_vol & (z < -z_entrada)
    cond_caro = valido & filtro_vol & (z > z_entrada)
    cond_cruce_cero = valido & (
        ((z >= 0) & (z.shift(1) < 0)) | ((z <= 0) & (z.shift(1) > 0))
    )

    z_vals = z.to_numpy()
    barato = cond_barato.to_numpy()
    caro = cond_caro.to_numpy()
    cruce = cond_cruce_cero.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if cruce[i] or barras_en_pos >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cruce[i] or barras_en_pos >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if barato[i] and not caro[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro[i] and not barato[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto