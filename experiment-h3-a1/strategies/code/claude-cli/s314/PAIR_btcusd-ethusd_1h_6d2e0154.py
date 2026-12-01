import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 300, "int"),
    "umbral_entrada": (1.2, 3.0, "float"),
    "umbral_salida": (0.3, 1.2, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (24, 240, "int"),
}


def _zscore_components(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a - log_b
    media = r.rolling(ventana, min_periods=ventana).mean()
    desv = r.rolling(ventana, min_periods=ventana).std()
    z = (r - media) / desv.replace(0, np.nan)
    return r, media, desv, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, z_stop, hold_max):
    ventana = int(ventana)
    hold_max = int(hold_max)

    r, media, desv, z = _zscore_components(df_a, df_b, ventana)

    # volatilidad realizada del spread en las ultimas 24 barras
    vol_spread = r.diff().rolling(24, min_periods=24).std()

    # umbral de calma: cuartil superior (75%) de esa vol en los ultimos 30 dias (24*30 barras 1h)
    ventana_calma = 24 * 30
    q75_vol = vol_spread.rolling(ventana_calma, min_periods=ventana_calma).quantile(0.75)

    calma = vol_spread < q75_vol

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_spread"] = vol_spread
    out["q75_vol_spread"] = q75_vol
    out["calma"] = calma
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, z_stop, hold_max):
    ventana = int(ventana)
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, z_stop, hold_max)
    z = ind["z"]
    calma = ind["calma"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    calma_vals = calma.to_numpy()

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        calmai = calma_vals[i]

        if np.isnan(zi):
            continue

        if estado == 0:
            if calmai and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif calmai and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or zi < -z_stop or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or zi > z_stop or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto