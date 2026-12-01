import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.5, "float"),
    "velas_max": (5, 60, "int"),
    "ventana_regimen": (50, 400, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, velas_max, ventana_regimen):
    ventana = int(ventana)
    velas_max = int(velas_max)
    ventana_regimen = int(ventana_regimen)

    idx_comun = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx_comun, "close"].astype(float)
    close_b = df_b.loc[idx_comun, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    desv_segura = desv.where(desv > 0, np.nan)
    z = (spread - media) / desv_segura

    mediana_desv = desv.rolling(window=ventana_regimen, min_periods=ventana_regimen).median()
    regimen_activo = desv > mediana_desv

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "mediana_desv": mediana_desv,
            "regimen_activo": regimen_activo,
        },
        index=idx_comun,
    )

    out = out.reindex(df_a.index)
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, velas_max, ventana_regimen):
    ind = indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, velas_max, ventana_regimen)

    z_vals = ind["z"].to_numpy(copy=True)
    reg_vals = ind["regimen_activo"].fillna(False).to_numpy(copy=True)

    n = len(ind.index)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0
    velas_en_posicion = 0

    for i in range(n):
        z_i = z_vals[i]
        reg_i = bool(reg_vals[i])

        if np.isnan(z_i):
            if posicion != 0:
                velas_en_posicion += 1
            continue

        if posicion == 0:
            if reg_i and z_i < -umbral_entrada_z:
                entradas_largo[i] = True
                posicion = 1
                velas_en_posicion = 0
            elif reg_i and z_i > umbral_entrada_z:
                entradas_corto[i] = True
                posicion = -1
                velas_en_posicion = 0
        elif posicion == 1:
            velas_en_posicion += 1
            if abs(z_i) < umbral_salida_z or velas_en_posicion >= velas_max:
                salidas_largo[i] = True
                posicion = 0
                velas_en_posicion = 0
        elif posicion == -1:
            velas_en_posicion += 1
            if abs(z_i) < umbral_salida_z or velas_en_posicion >= velas_max:
                salidas_corto[i] = True
                posicion = 0
                velas_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=ind.index)
    salidas_largo = pd.Series(salidas_largo, index=ind.index)
    entradas_corto = pd.Series(entradas_corto, index=ind.index)
    salidas_corto = pd.Series(salidas_corto, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto