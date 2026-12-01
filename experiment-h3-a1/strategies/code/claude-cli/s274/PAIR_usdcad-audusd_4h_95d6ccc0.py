import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.2, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "vol_max": (1.2, 4.0, "float"),
    "hold_max": (5, 90, "int"),
}


def _spread(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    return log_a.add(log_b, fill_value=np.nan)


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_max, hold_max):
    spread = _spread(df_a, df_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    desv_mediana = desv.rolling(window=ventana, min_periods=ventana).median()

    z = (spread - media) / desv.replace(0.0, np.nan)

    vol_ratio = desv / desv_mediana.replace(0.0, np.nan)
    regimen_ok = vol_ratio <= vol_max

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["desv_mediana"] = desv_mediana
    out["vol_ratio"] = vol_ratio
    out["z"] = z
    out["regimen_ok"] = regimen_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_max, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_max, hold_max)
    z = ind["z"]
    regimen_ok = ind["regimen_ok"].fillna(False)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    umbral_stop = umbral_z_entrada + 1.5

    z_vals = z.to_numpy()
    regimen_vals = regimen_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ok = regimen_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if ok and zi < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif ok and zi > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_z_salida or barras_en_pos >= hold_max or zi < -umbral_stop:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_z_salida or barras_en_pos >= hold_max or zi > umbral_stop:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto