import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "barras_max": (10, 100, "int"),
    "mult_vol": (1.3, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_stop, barras_max, mult_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desvio

    ret_spread = spread.diff()
    vol_reciente = ret_spread.rolling(window=20, min_periods=20).std()
    vol_mediana = vol_reciente.rolling(window=ventana, min_periods=ventana).median()

    filtro_vol = vol_reciente <= (mult_vol * vol_mediana)

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["media"] = media
    df["desvio"] = desvio
    df["zscore"] = zscore
    df["vol_reciente"] = vol_reciente
    df["vol_mediana"] = vol_mediana
    df["filtro_vol"] = filtro_vol

    return df


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_stop, barras_max, mult_vol):
    df = indicators(df_a, df_b, ventana, umbral_z, umbral_stop, barras_max, mult_vol)

    zscore = df["zscore"]
    filtro_vol = df["filtro_vol"].fillna(False)

    n = len(df)
    entradas_largo = pd.Series(False, index=df.index)
    salidas_largo = pd.Series(False, index=df.index)
    entradas_corto = pd.Series(False, index=df.index)
    salidas_corto = pd.Series(False, index=df.index)

    z_vals = zscore.to_numpy()
    vol_ok = filtro_vol.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if vol_ok[i] and z < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vol_ok[i] and z > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False

            if posicion == 1:
                if z >= 0:
                    salir = True
                elif z < -umbral_stop:
                    salir = True
                elif barras_en_pos >= barras_max:
                    salir = True

                if salir:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

            elif posicion == -1:
                if z <= 0:
                    salir = True
                elif z > umbral_stop:
                    salir = True
                elif barras_en_pos >= barras_max:
                    salir = True

                if salir:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto