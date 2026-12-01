import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
    "vol_pct_min": (5.0, 40.0, "float"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pct_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # sintético eurchf: largo eur, corto chf vía dólar
    spread = log_a + log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv.replace(0.0, np.nan)

    # percentil móvil (500 barras) de la desviación típica, usando solo pasado
    ventana_percentil = 500
    vol_percentil = desv.rolling(ventana_percentil, min_periods=ventana).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_percentil"] = vol_percentil
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pct_min):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pct_min)
    z = ind["z"]
    vol_percentil = ind["vol_percentil"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_percentil.to_numpy()

    valido = ~np.isnan(z_vals) & ~np.isnan(vol_vals)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido[i]:
            if posicion != 0:
                barras_en_posicion += 1
            continue

        zi = z_vals[i]
        filtro_vol = vol_vals[i] >= vol_pct_min

        if posicion == 0:
            if filtro_vol and zi <= -entry_z:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif filtro_vol and zi >= entry_z:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -exit_z or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= exit_z or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto