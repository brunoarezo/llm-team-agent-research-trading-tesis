import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (40, 300, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "mult_disp": (1.0, 2.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, n_z, umbral_z=None, z_entrada=None, z_salida=None,
               mult_disp=None, hold_max=None):
    # Nota: la firma real usada por generate_signals es la de abajo;
    # esta función se mantiene con los mismos nombres de parámetros que PARAM_SPACE.
    pass


def indicators(df_a, df_b, n_z, z_entrada, z_salida, mult_disp, hold_max):
    n_z = int(n_z)
    hold_max = int(hold_max)

    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.reindex(idx)
    close_b = close_b.reindex(idx)

    log_spread = np.log(close_a) - np.log(close_b)

    media = log_spread.rolling(window=n_z, min_periods=n_z).mean()
    std = log_spread.rolling(window=n_z, min_periods=n_z).std(ddof=0)

    z_score = (log_spread - media) / std

    ventana_disp = 3 * n_z
    mediana_std = std.rolling(window=ventana_disp, min_periods=ventana_disp).median()
    filtro_disp_ok = std <= (mult_disp * mediana_std)

    out = pd.DataFrame(index=idx)
    out["log_spread"] = log_spread
    out["media_spread"] = media
    out["std_spread"] = std
    out["z_score"] = z_score
    out["mediana_std_disp"] = mediana_std
    out["filtro_disp_ok"] = filtro_disp_ok

    return out


def generate_signals(df_a, df_b, n_z, z_entrada, z_salida, mult_disp, hold_max):
    n_z = int(n_z)
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, n_z, z_entrada, z_salida, mult_disp, hold_max)
    z = ind["z_score"]
    disp_ok = ind["filtro_disp_ok"].fillna(False)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    disp_vals = disp_ok.values

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        di = disp_vals[i]

        if np.isnan(zi):
            # sin datos suficientes: no se opera, no se cierra por fuerza aqui
            if estado != 0:
                barras_en_pos += 1
            continue

        if estado == 0:
            valido = di
            if valido and zi <= -z_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif valido and zi >= z_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if zi >= -z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if zi <= z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto