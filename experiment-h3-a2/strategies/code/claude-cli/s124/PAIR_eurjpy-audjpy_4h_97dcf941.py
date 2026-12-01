import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "mult_amplitud": (0.5, 2.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, mult_amplitud, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media_spread = spread.rolling(ventana, min_periods=ventana).mean()
    desv_spread = spread.rolling(ventana, min_periods=ventana).std()
    z_score = (spread - media_spread) / desv_spread

    ventana_ref = 4 * ventana
    amplitud_referencia = desv_spread.rolling(ventana_ref, min_periods=ventana_ref).median()
    condicion_amplitud = desv_spread > (mult_amplitud * amplitud_referencia)

    df = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media_spread,
            "desv_spread": desv_spread,
            "z_score": z_score,
            "amplitud_actual": desv_spread,
            "amplitud_referencia": amplitud_referencia,
            "condicion_amplitud": condicion_amplitud,
        },
        index=idx,
    )
    return df


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, mult_amplitud, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, mult_amplitud, hold_max)
    idx = ind.index
    z = ind["z_score"]
    cond_amp = ind["condicion_amplitud"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 sin posicion, 1 largo spread (largo A / corto B), -1 corto spread
    barras_en_posicion = 0

    for i in range(len(idx)):
        zi = z.iloc[i]
        ci = cond_amp.iloc[i]
        if pd.isna(zi) or pd.isna(ci):
            continue

        if posicion == 0:
            if ci and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif ci and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_reversion = abs(zi) < umbral_salida
            salir_por_tiempo = barras_en_posicion >= hold_max

            if posicion == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto