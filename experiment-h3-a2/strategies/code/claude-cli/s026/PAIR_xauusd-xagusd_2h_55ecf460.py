import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "max_bars": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, max_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    ratio = (log_a - log_b).reindex(close_a.index)

    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (ratio - media) / desv
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=close_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, max_bars):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, max_bars)
    z = ind["zscore"]
    z_prev = z.shift(1)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & z_prev.notna()

    # Señales de cruce: el z-score entra en zona extrema viniendo de la banda
    cruce_abajo = valido & (z_prev > -entry_z) & (z <= -entry_z)
    cruce_arriba = valido & (z_prev < entry_z) & (z >= entry_z)

    # Vuelta a la banda central (para salida por reversión)
    vuelta_centro_desde_abajo = valido & (z_prev <= -exit_z) & (z > -exit_z)
    vuelta_centro_desde_arriba = valido & (z_prev >= exit_z) & (z < exit_z)

    z_vals = z.to_numpy()
    cruce_abajo_arr = cruce_abajo.to_numpy()
    cruce_arriba_arr = cruce_arriba.to_numpy()
    vuelta_desde_abajo_arr = vuelta_centro_desde_abajo.to_numpy()
    vuelta_desde_arriba_arr = vuelta_centro_desde_arriba.to_numpy()
    z_notna_arr = z.notna().to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 0:
            if cruce_abajo_arr[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cruce_arriba_arr[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if vuelta_desde_abajo_arr[i] or barras_en_pos >= max_bars or not z_notna_arr[i]:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if vuelta_desde_arriba_arr[i] or barras_en_pos >= max_bars or not z_notna_arr[i]:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto