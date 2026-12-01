import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ancla": (200, 800, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "z_salida": (0.2, 1.0, "float"),
    "mult_disp": (1.2, 3.0, "float"),
    "hold_max": (20, 200, "int"),
}


def indicators(df_a, df_b, n_ancla, z_entrada, z_salida, mult_disp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    min_periods = max(10, n_ancla // 4)
    media_ancla = log_spread.rolling(window=n_ancla, min_periods=min_periods).mean()
    desv_ancla = log_spread.rolling(window=n_ancla, min_periods=min_periods).std()

    desv_corta = log_spread.rolling(window=20, min_periods=10).std()

    z = (log_spread - media_ancla) / desv_ancla

    ratio_disp = desv_corta / desv_ancla

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "media_ancla": media_ancla,
            "desv_ancla": desv_ancla,
            "desv_corta": desv_corta,
            "ratio_disp": ratio_disp,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_ancla, z_entrada, z_salida, mult_disp, hold_max):
    ind = indicators(df_a, df_b, n_ancla, z_entrada, z_salida, mult_disp, hold_max)

    z = ind["z"]
    ratio_disp = ind["ratio_disp"]

    valido = z.notna() & ratio_disp.notna()
    descomprimido = ratio_disp > mult_disp

    entradas_largo = valido & (~descomprimido) & (z < -z_entrada)
    entradas_corto = valido & (~descomprimido) & (z > z_entrada)

    # Aseguramos exclusividad estricta entre entradas
    entradas_largo = entradas_largo & (~entradas_corto)

    salidas_por_z = z.notna() & (z.abs() < z_salida)

    n = len(z)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_z_arr = salidas_por_z.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if salidas_z_arr[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salidas_z_arr[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0

    idx = df_a.index
    entradas_largo_final = pd.Series(entradas_largo_arr, index=idx) & entradas_largo
    entradas_corto_final = pd.Series(entradas_corto_arr, index=idx) & entradas_corto
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto