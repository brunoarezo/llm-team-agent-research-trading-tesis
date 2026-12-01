import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "n_vol": (5, 60, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, n_vol, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / desvio.replace(0, np.nan)

    ret_spread = spread.diff()
    vol_spread = ret_spread.rolling(window=n_vol, min_periods=n_vol).std()

    vol_percentil = vol_spread.rolling(window=250, min_periods=250).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore
    out["vol_spread"] = vol_spread
    out["vol_percentil"] = vol_percentil
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, n_vol, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, n_vol, hold_max)
    zscore = ind["zscore"]
    vol_percentil = ind["vol_percentil"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = zscore.values
    vol_vals = vol_percentil.values

    dias_decil_superior = 0.9

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]
        vp = vol_vals[i]

        if np.isnan(z) or np.isnan(vp):
            continue

        if posicion == 0:
            no_dislocado = vp < dias_decil_superior
            if z < -umbral_z and no_dislocado:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif z > umbral_z and no_dislocado:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            revertido = abs(z) < umbral_salida
            tiempo_agotado = barras_en_pos >= hold_max

            if posicion == 1 and (revertido or tiempo_agotado):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (revertido or tiempo_agotado):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto