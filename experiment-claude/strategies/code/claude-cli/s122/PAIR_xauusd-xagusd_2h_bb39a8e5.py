import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (30, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _ratio_stats(df_a, df_b, ventana):
    """Calcula log-ratio, media móvil, desviación móvil y z-score,
    alineado sobre el índice común de ambas series, usando solo
    información de barras ya cerradas (rolling causal, sin center)."""
    common_index = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a.loc[common_index, "close"].astype(float)
    close_b = df_b.loc[common_index, "close"].astype(float)

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std(ddof=1)

    desv_valida = desv.where(desv > 0)
    z = (ratio - media) / desv_valida

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "desviacion": desv_valida,
            "z": z,
        },
        index=common_index,
    )
    return out


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    ind = _ratio_stats(df_a, df_b, ventana)
    # Reindexamos al índice de df_a para que el resultado quede alineado
    # con los marcos de entrada, sin modificar df_a/df_b en ningún momento.
    ind = ind.reindex(df_a.index)
    return ind


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    ind = _ratio_stats(df_a, df_b, ventana)
    common_index = ind.index
    n = len(common_index)

    z = ind["z"]
    prev_z = z.shift(1)

    valid = z.notna() & prev_z.notna()
    cruza_largo = valid & (z < -entry_z) & (prev_z >= -entry_z)
    cruza_corto = valid & (z > entry_z) & (prev_z <= entry_z)

    # Lecturas a arrays de numpy (solo lectura, nunca se escribe sobre ellos).
    z_arr = z.to_numpy()
    cruza_largo_arr = cruza_largo.to_numpy()
    cruza_corto_arr = cruza_corto.to_numpy()

    # Arrays de salida recién asignados: siempre son escribibles, evitando
    # el error de "assignment destination is read-only" que aparece al
    # intentar mutar vistas (por ejemplo .values de columnas del DataFrame).
    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    entrada_idx = -1

    for i in range(n):
        zi = z_arr[i]
        if np.isnan(zi):
            continue

        if estado == 0:
            if cruza_largo_arr[i]:
                entradas_largo_arr[i] = True
                estado = 1
                entrada_idx = i
            elif cruza_corto_arr[i]:
                entradas_corto_arr[i] = True
                estado = -1
                entrada_idx = i
        else:
            az = abs(zi)
            barras_en_posicion = i - entrada_idx
            debe_salir = (az <= exit_z) or (az >= stop_z) or (barras_en_posicion >= hold_max)
            if debe_salir:
                if estado == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                estado = 0
                entrada_idx = -1

    entradas_largo = pd.Series(entradas_largo_arr, index=common_index).reindex(df_a.index, fill_value=False)
    salidas_largo = pd.Series(salidas_largo_arr, index=common_index).reindex(df_a.index, fill_value=False)
    entradas_corto = pd.Series(entradas_corto_arr, index=common_index).reindex(df_a.index, fill_value=False)
    salidas_corto = pd.Series(salidas_corto_arr, index=common_index).reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto