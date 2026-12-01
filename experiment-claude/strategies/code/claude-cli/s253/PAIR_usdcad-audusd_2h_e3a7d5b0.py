import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_z": (60, 250, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "mult_vol": (1.2, 4.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, mult_vol, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    norm_a = close_a / close_a.iloc[0]
    norm_b = close_b / close_b.iloc[0]

    log_ratio = np.log(norm_a / norm_b)

    media = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desviacion = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)
    desviacion_segura = desviacion.replace(0.0, np.nan)

    zscore = (log_ratio - media) / desviacion_segura

    ret_ratio = log_ratio.diff()
    vol_realizada = ret_ratio.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)
    vol_mediana_500 = vol_realizada.rolling(window=500, min_periods=ventana_z).median()

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["vol_realizada"] = vol_realizada
    out["vol_mediana_500"] = vol_mediana_500
    out["vol_ratio"] = vol_realizada / vol_mediana_500.replace(0.0, np.nan)
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, mult_vol, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, mult_vol, hold_max)
    zscore = ind["zscore"]
    vol_ratio = ind["vol_ratio"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = zscore.notna() & vol_ratio.notna()
    vol_controlada = vol_ratio <= mult_vol

    z_vals = zscore.to_numpy()
    valido_vals = valido.to_numpy()
    vol_ok_vals = vol_controlada.to_numpy()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]
        es_valido = valido_vals[i]
        vol_ok = vol_ok_vals[i]

        if posicion == 0:
            if es_valido and vol_ok:
                if z < -umbral_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif z > umbral_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                salir = (es_valido and z > -umbral_salida) or (barras_en_pos >= hold_max)
                if salir:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                salir = (es_valido and z < umbral_salida) or (barras_en_pos >= hold_max)
                if salir:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto