import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 0.5, "float"),
    "hold_max": (10, 150, "int"),
    "vol_floor": (0.05, 0.6, "float"),
}


def _componentes(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b
    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std()
    z = (s - media) / desv
    return s, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_floor):
    s, media, desv, z = _componentes(df_a, df_b, ventana)

    # Filtro de volatilidad: la desviacion actual del spread debe superar
    # el percentil vol_floor de su propia historia reciente (causal).
    vol_window = max(int(ventana) * 4, 60)
    umbral_vol = desv.rolling(vol_window, min_periods=vol_window).quantile(vol_floor)
    vol_ok = desv >= umbral_vol

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["umbral_vol"] = umbral_vol
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_floor):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_floor)
    z = ind["z"].values
    vol_ok = ind["vol_ok"].fillna(False).values

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 flat, 1 largo spread (largo A / corto B), -1 corto spread
    barra_entrada = -1

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue
        vi = vol_ok[i]

        if posicion == 0:
            if vi and zi < -umbral_z:
                posicion = 1
                barra_entrada = i
                entradas_largo.iloc[i] = True
            elif vi and zi > umbral_z:
                posicion = -1
                barra_entrada = i
                entradas_corto.iloc[i] = True

        elif posicion == 1:
            barras_en_pos = i - barra_entrada
            if zi >= -umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barra_entrada = -1

        elif posicion == -1:
            barras_en_pos = i - barra_entrada
            if zi <= umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barra_entrada = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto