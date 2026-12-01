import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "vol_min_pct": (0.3, 0.7, "float"),
}


def _spread(df_a, df_b):
    a0 = df_a["close"].iloc[0]
    b0 = df_b["close"].iloc[0]
    log_a = np.log(df_a["close"] / a0)
    log_b = np.log(df_b["close"] / b0)
    return log_a + log_b


def indicators(df_a, df_b, ventana, umbral_z=None, z_entrada=None, z_salida=None,
                hold_max=None, vol_min_pct=None):
    spread = _spread(df_a, df_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv.replace(0, np.nan)

    desv_mediana_hist = desv.expanding(min_periods=ventana).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana_hist"] = desv_mediana_hist
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_min_pct):
    ind = indicators(df_a, df_b, ventana)
    z = ind["z"]
    desv = ind["desv"]
    desv_mediana_hist = ind["desv_mediana_hist"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    desv_vals = desv.values
    desv_med_vals = desv_mediana_hist.values

    # filtro de movimiento: la desviación de la ventana debe superar
    # una fracción de su mediana histórica (spread activo, no comprimido)
    vol_activa = np.zeros(n, dtype=bool)
    for i in range(n):
        dv = desv_vals[i]
        dm = desv_med_vals[i]
        if not math.isnan(dv) and not math.isnan(dm) and dm > 0:
            vol_activa[i] = dv > (vol_min_pct * dm)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if math.isnan(zi):
            continue

        if posicion == 0:
            if zi < -z_entrada and vol_activa[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada and vol_activa[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto