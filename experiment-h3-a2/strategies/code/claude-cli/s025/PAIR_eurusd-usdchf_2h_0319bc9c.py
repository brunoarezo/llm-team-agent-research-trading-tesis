import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx).astype(float)
    close_b = df_b["close"].reindex(idx).astype(float)

    s = np.log(close_a) + np.log(close_b)
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (s - media) / desv

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras)
    idx = ind.index
    n = len(idx)

    # Copia explícita y escribible: nunca se opera sobre una vista de solo lectura.
    z_vals = ind["z"].to_numpy(dtype=float, copy=True)

    entradas_largo = pd.Series(False, index=idx, dtype=bool)
    salidas_largo = pd.Series(False, index=idx, dtype=bool)
    entradas_corto = pd.Series(False, index=idx, dtype=bool)
    salidas_corto = pd.Series(False, index=idx, dtype=bool)

    # Listas nuevas (no vistas de arrays existentes) para fijar las señales.
    largo_in = [False] * n
    largo_out = [False] * n
    corto_in = [False] * n
    corto_out = [False] * n

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if posicion == 0:
            if np.isnan(zi):
                continue
            z_prev = z_vals[i - 1] if i > 0 else np.nan
            if np.isnan(z_prev):
                continue

            cruzo_abajo = (zi < -umbral_z) and (abs(z_prev) < umbral_z)
            cruzo_arriba = (zi > umbral_z) and (abs(z_prev) < umbral_z)

            if cruzo_abajo:
                largo_in[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cruzo_arriba:
                corto_in[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            zi_abs = abs(zi) if not np.isnan(zi) else np.inf

            if posicion == 1:
                if zi_abs < umbral_salida or barras_en_pos >= max_barras:
                    largo_out[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if zi_abs < umbral_salida or barras_en_pos >= max_barras:
                    corto_out[i] = True
                    posicion = 0
                    barras_en_pos = 0

    entradas_largo = pd.Series(largo_in, index=idx, dtype=bool)
    salidas_largo = pd.Series(largo_out, index=idx, dtype=bool)
    entradas_corto = pd.Series(corto_in, index=idx, dtype=bool)
    salidas_corto = pd.Series(corto_out, index=idx, dtype=bool)

    # Realinear al índice original de df_a por si hubiera huecos entre patas.
    entradas_largo = entradas_largo.reindex(df_a.index, fill_value=False)
    salidas_largo = salidas_largo.reindex(df_a.index, fill_value=False)
    entradas_corto = entradas_corto.reindex(df_a.index, fill_value=False)
    salidas_corto = salidas_corto.reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto