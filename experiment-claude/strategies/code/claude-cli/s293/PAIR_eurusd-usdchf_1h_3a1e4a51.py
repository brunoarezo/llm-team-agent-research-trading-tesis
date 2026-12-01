import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (40, 160, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "max_pendiente": (0.2, 2.0, "float"),
    "hold_max": (20, 300, "int"),
}


def indicators(df_a, df_b, n_media, z_entrada, z_salida, max_pendiente, hold_max):
    n_media = int(n_media)
    hold_max = int(hold_max)

    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) + np.log(close_b)
    s = s.reindex(df_a.index)

    media = s.rolling(window=n_media, min_periods=n_media).mean()
    desvio = s.rolling(window=n_media, min_periods=n_media).std()

    z = (s - media) / desvio

    n_pendiente = max(int(n_media / 4), 2)
    pendiente_media = media.diff(n_pendiente) / n_pendiente
    pendiente_std = pendiente_media.rolling(window=n_media, min_periods=n_media).std()
    pendiente_norm = pendiente_media / pendiente_std

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["pendiente_media"] = pendiente_media
    out["pendiente_norm"] = pendiente_norm

    return out


def generate_signals(df_a, df_b, n_media, z_entrada, z_salida, max_pendiente, hold_max):
    ind = indicators(df_a, df_b, n_media, z_entrada, z_salida, max_pendiente, hold_max)

    z = ind["z"]
    pendiente_ok = ind["pendiente_norm"].abs() < max_pendiente

    valido = z.notna() & pendiente_ok.notna()

    entradas_largo = (z < -z_entrada) & pendiente_ok & valido
    entradas_corto = (z > z_entrada) & pendiente_ok & valido

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = z.index
    z_vals = z.values
    entrada_l_vals = entradas_largo.values
    entrada_c_vals = entradas_corto.values

    salir_largo = np.zeros(n, dtype=bool)
    salir_corto = np.zeros(n, dtype=bool)
    abrir_largo_final = np.zeros(n, dtype=bool)
    abrir_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        cierre_por_z = (not np.isnan(zi)) and (abs(zi) < z_salida)

        if en_largo:
            barras_en_pos += 1
            if cierre_por_z or barras_en_pos >= hold_max:
                salir_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cierre_por_z or barras_en_pos >= hold_max:
                salir_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entrada_l_vals[i]:
                abrir_largo_final[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entrada_c_vals[i]:
                abrir_corto_final[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_final = pd.Series(abrir_largo_final, index=idx)
    entradas_corto_final = pd.Series(abrir_corto_final, index=idx)
    salidas_largo_final = pd.Series(salir_largo, index=idx)
    salidas_corto_final = pd.Series(salir_corto, index=idx)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final