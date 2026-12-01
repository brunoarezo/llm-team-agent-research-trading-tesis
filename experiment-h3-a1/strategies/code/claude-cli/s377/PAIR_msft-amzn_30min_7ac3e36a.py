import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media_raw = spread.rolling(window=ventana, min_periods=ventana).mean()
    std_raw = spread.rolling(window=ventana, min_periods=ventana).std()

    # Desplazamos una barra para no usar la barra en curso en el calculo
    media = media_raw.shift(1)
    std = std_raw.shift(1)

    zscore = (spread - media) / std.replace(0, np.nan)

    # Percentil de la desviacion movil (sin usar la barra actual tampoco,
    # usamos std ya desplazada) sobre los ultimos 250 valores
    std_rank = std.rolling(window=250, min_periods=50).apply(
        lambda x: (x <= x.iloc[-1]).mean(), raw=False
    )

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["media"] = media
    df["std"] = std
    df["zscore"] = zscore
    df["std_rank"] = std_rank

    return df


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max)

    zscore = ind["zscore"]
    std_rank = ind["std_rank"]

    valido = zscore.notna() & std_rank.notna()
    no_dislocado = std_rank < 0.9

    cond_largo = (zscore < -umbral_z_entrada) & no_dislocado & valido
    cond_corto = (zscore > umbral_z_entrada) & no_dislocado & valido
    cond_salida_cruce = (zscore.abs() < umbral_z_salida) & valido

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    cond_largo_vals = cond_largo.values
    cond_corto_vals = cond_corto.values
    cond_salida_vals = cond_salida_cruce.values

    for i in range(n):
        if posicion == 0:
            if cond_largo_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cond_corto_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            agotado = barras_en_posicion >= hold_max
            if posicion == 1:
                if cond_salida_vals[i] or agotado:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                if cond_salida_vals[i] or agotado:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto