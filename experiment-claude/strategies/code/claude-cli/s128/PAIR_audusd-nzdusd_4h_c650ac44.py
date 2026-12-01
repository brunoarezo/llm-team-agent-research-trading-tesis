import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    # Spread en log del par audusd/nzdusd sobre barras 4h cerradas.
    s = np.log(df_a["close"]) - np.log(df_b["close"])

    media = s.rolling(ventana, min_periods=ventana).mean()
    sd = s.rolling(ventana, min_periods=ventana).std()

    z = (s - media) / sd
    z_prev = z.shift(1)

    banda_entrada_sup = media + umbral_entrada * sd
    banda_entrada_inf = media - umbral_entrada * sd
    banda_salida_sup = media + umbral_salida * sd
    banda_salida_inf = media - umbral_salida * sd

    out = pd.DataFrame(
        {
            "spread": s,
            "media": media,
            "sd": sd,
            "z": z,
            "z_prev": z_prev,
            "banda_entrada_sup": banda_entrada_sup,
            "banda_entrada_inf": banda_entrada_inf,
            "banda_salida_sup": banda_salida_sup,
            "banda_salida_inf": banda_salida_inf,
            "hold_max": hold_max,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    z_prev = ind["z_prev"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    zp_vals = z_prev.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zpi = zp_vals[i]

        if np.isnan(zi) or np.isnan(zpi):
            continue

        if position == 0:
            # Largo: spread barato y ya iniciando el giro (evita entrar en plena expansión)
            if zi < -umbral_entrada and zi > zpi:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            # Corto: condición simétrica
            elif zi > umbral_entrada and zi < zpi:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < umbral_salida or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < umbral_salida or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto