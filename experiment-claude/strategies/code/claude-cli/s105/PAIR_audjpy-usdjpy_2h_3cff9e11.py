import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "max_barras": (10, 150, "int"),
    "min_vol_ratio": (0.3, 1.2, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, min_vol_ratio):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(ventana, min_periods=ventana).std()
    z_score = (spread - media) / desviacion

    vol_mediana = desviacion.rolling(200, min_periods=50).median()

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z_score": z_score,
            "vol_mediana": vol_mediana,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, min_vol_ratio):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, min_vol_ratio)

    z_vals = ind["z_score"].values
    desv_vals = ind["desviacion"].values
    vol_med_vals = ind["vol_mediana"].values

    n = len(z_vals)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        di = desv_vals[i]
        vmi = vol_med_vals[i]

        valido = np.isfinite(zi) and np.isfinite(di) and np.isfinite(vmi) and di > 0
        vol_ok = valido and (di > min_vol_ratio * vmi)

        salio_esta_barra = False

        if posicion == 1:
            barras_en_posicion += 1
            if (valido and zi >= -umbral_salida) or barras_en_posicion >= max_barras:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
                salio_esta_barra = True
        elif posicion == -1:
            barras_en_posicion += 1
            if (valido and zi <= umbral_salida) or barras_en_posicion >= max_barras:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0
                salio_esta_barra = True

        if posicion == 0 and not salio_esta_barra:
            if valido and vol_ok and zi < -umbral_entrada:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif valido and vol_ok and zi > umbral_entrada:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )