import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    df_a, df_b = df_a.align(df_b, join="inner", axis=0)

    close_a = df_a["close"]  # usdchf
    close_b = df_b["close"]  # eurusd

    ratio = close_a / close_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (ratio - media) / desviacion
    s_mediana = desviacion.rolling(window=ventana, min_periods=ventana).median()

    return pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "s_mediana": s_mediana,
        }
    )


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    z = ind["z"]
    desviacion = ind["desviacion"]
    s_mediana = ind["s_mediana"]
    idx = z.index

    z_prev = z.shift(1)

    cruce_abajo = (z_prev >= -z_entrada) & (z < -z_entrada)
    cruce_arriba = (z_prev <= z_entrada) & (z > z_entrada)
    filtro_dispersion = desviacion > s_mediana

    valid = z.notna() & z_prev.notna() & desviacion.notna() & s_mediana.notna()

    senal_entrada_largo = (cruce_abajo & filtro_dispersion & valid).to_numpy()
    senal_entrada_corto = (cruce_arriba & filtro_dispersion & valid).to_numpy()
    z_np = z.to_numpy()

    n = len(z)
    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_np[i]

        if posicion == 0:
            if senal_entrada_largo[i]:
                posicion = 1
                barras_en_posicion = 0
                entradas_largo[i] = True
            elif senal_entrada_corto[i]:
                posicion = -1
                barras_en_posicion = 0
                entradas_corto[i] = True
        else:
            barras_en_posicion += 1
            salir = (not pd.isna(zi) and abs(zi) <= z_salida) or (barras_en_posicion >= hold_max)
            if salir:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )