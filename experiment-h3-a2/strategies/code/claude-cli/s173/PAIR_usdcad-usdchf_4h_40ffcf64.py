import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "k_vol": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _alinear(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)
    return a, b, idx


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, k_vol, hold_max):
    close_a, close_b, idx = _alinear(df_a, df_b)

    r = np.log(close_a) - np.log(close_b)

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (r - media) / desv.replace(0.0, np.nan)

    ventana_larga = int(ventana * 5)
    desv_mediana_larga = desv.rolling(window=ventana_larga, min_periods=ventana).median()

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana_larga"] = desv_mediana_larga
    out["regimen_normal"] = desv <= (k_vol * desv_mediana_larga)
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, k_vol, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, k_vol, hold_max)
    idx = ind.index

    z_vals = ind["z"].to_numpy()
    ok_vals = ind["regimen_normal"].fillna(False).to_numpy()

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    estado = 0  # 0 sin posicion, 1 largo spread (largo A / corto B), -1 corto spread
    barras_en_pos = 0

    for i in range(len(idx)):
        zi = z_vals[i]
        oki = ok_vals[i]

        if np.isnan(zi):
            continue

        if estado == 0:
            if oki and zi <= -umbral_z:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif oki and zi >= umbral_z:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if zi >= -umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if zi <= umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto