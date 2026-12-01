import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_ratio - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, hold_max)
    z = ind["zscore"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0
    barras_desde_senal = 10 ** 9  # suficientemente grande al inicio

    for i in range(n):
        zi = z_vals[i]
        z_valido = not math.isnan(zi)

        z_prev = z_vals[i - 1] if i > 0 else np.nan
        z_prev_valido = not math.isnan(z_prev) if i > 0 else False

        if posicion == 0:
            if z_valido and barras_desde_senal >= 2:
                if zi <= -umbral_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                    barras_desde_senal = 0
                elif zi >= umbral_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
                    barras_desde_senal = 0
        else:
            barras_en_pos += 1
            cruce_a_favor = False
            if posicion == 1 and z_valido and z_prev_valido:
                # cruce del z-score hacia arriba por cero (contrario a la entrada en largo)
                if z_prev < 0.0 and zi >= 0.0:
                    cruce_a_favor = True
            elif posicion == -1 and z_valido and z_prev_valido:
                # cruce del z-score hacia abajo por cero (contrario a la entrada en corto)
                if z_prev > 0.0 and zi <= 0.0:
                    cruce_a_favor = True

            tope_tiempo = barras_en_pos >= hold_max

            if cruce_a_favor or tope_tiempo:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
                barras_desde_senal = 0

        barras_desde_senal += 1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto