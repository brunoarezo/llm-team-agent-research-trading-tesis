import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (20, 120, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _residuo_z(df_a, df_b, n_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    residuo = (log_a - log_b).reindex(df_a.index)
    media = residuo.rolling(n_z, min_periods=n_z).mean()
    sigma = residuo.rolling(n_z, min_periods=n_z).std()
    z = (residuo - media) / sigma.replace(0.0, np.nan)
    return residuo, media, sigma, z


def indicators(df_a, df_b, n_z, umbral_z, umbral_salida, z_stop, hold_max):
    n_larga = max(n_z * 4, 40)

    residuo, media, sigma, z = _residuo_z(df_a, df_b, n_z)

    # dispersión de retornos del residuo (barra a barra) sobre n_z,
    # comparada con su mediana histórica de largo plazo (n_larga)
    ret_residuo = residuo.diff()
    vol_corta = ret_residuo.rolling(n_z, min_periods=n_z).std()
    vol_mediana_larga = vol_corta.rolling(n_larga, min_periods=n_larga).median()

    vol_ok = vol_corta < (1.5 * vol_mediana_larga)

    vol_tick_a = df_a["volume"].reindex(df_a.index)
    vol_tick_b = df_b["volume"].reindex(df_a.index)
    volumen_ok = (vol_tick_a > 0) & (vol_tick_b > 0)

    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = residuo
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["vol_corta"] = vol_corta
    out["vol_mediana_larga"] = vol_mediana_larga
    out["vol_ok"] = vol_ok
    out["volumen_ok"] = volumen_ok
    out["filtro_economico"] = vol_ok & volumen_ok
    return out


def generate_signals(df_a, df_b, n_z, umbral_z, umbral_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, n_z, umbral_z, umbral_salida, z_stop, hold_max)
    z = ind["z"]
    filtro = ind["filtro_economico"].fillna(False)

    z_valido = z.notna()

    cond_entrada_largo = (z < -umbral_z) & filtro & z_valido
    cond_entrada_corto = (z > umbral_z) & filtro & z_valido

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_arr = z.to_numpy()
    ent_largo_arr = cond_entrada_largo.to_numpy()
    ent_corto_arr = cond_entrada_corto.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_arr[i]
        zi_valida = not np.isnan(zi)

        if posicion == 0:
            if ent_largo_arr[i]:
                posicion = 1
                barras_en_posicion = 0
                entradas_largo.iloc[i] = True
            elif ent_corto_arr[i]:
                posicion = -1
                barras_en_posicion = 0
                entradas_corto.iloc[i] = True
        else:
            barras_en_posicion += 1
            salir = False
            if zi_valida:
                if abs(zi) <= umbral_salida:
                    salir = True
                elif abs(zi) >= z_stop:
                    salir = True
            if barras_en_posicion >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto