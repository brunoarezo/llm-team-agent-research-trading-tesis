import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (10, 120, "int"),
    "n_ref_vol": (50, 400, "int"),
}


def indicators(df_a, df_b, n_media, umbral_z, hold_max, n_ref_vol):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(n_media, min_periods=n_media).mean()
    desv = spread.rolling(n_media, min_periods=n_media).std()
    z = (spread - media) / desv

    # Filtro de rango operable: la volatilidad reciente del spread debe superar
    # su mediana de largo plazo (calculada solo con datos pasados, expanding).
    vol_mediana_larga = desv.rolling(n_ref_vol, min_periods=n_ref_vol).median()
    rango_operable = desv > vol_mediana_larga

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["media"] = media
    df["desv"] = desv
    df["z"] = z
    df["vol_mediana_larga"] = vol_mediana_larga
    df["rango_operable"] = rango_operable
    return df


def generate_signals(df_a, df_b, n_media, umbral_z, hold_max, n_ref_vol):
    ind = indicators(df_a, df_b, n_media, umbral_z, hold_max, n_ref_vol)
    z = ind["z"]
    rango_operable = ind["rango_operable"].fillna(False)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    ro_vals = rango_operable.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido = ro_vals[i] and not np.isnan(zi)

        if posicion == 0:
            if valido:
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            cruce_cero = False
            if posicion == 1 and not np.isnan(zi) and zi >= 0:
                cruce_cero = True
            elif posicion == -1 and not np.isnan(zi) and zi <= 0:
                cruce_cero = True

            tiempo_agotado = barras_en_pos >= hold_max

            if cruce_cero or tiempo_agotado:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto