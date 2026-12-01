import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (6, 96, "int"),
    "vol_mult_max": (1.2, 4.0, "float"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_b - log_a  # r = log(eth) - log(btc), asumiendo df_a=btc, df_b=eth
    media = r.rolling(ventana, min_periods=ventana).mean()
    desviacion = r.rolling(ventana, min_periods=ventana).std()
    z = (r - media) / desviacion
    return r, media, desviacion, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, vol_mult_max):
    r, media, desviacion, z = _spread_stats(df_a, df_b, ventana)

    # Volatilidad realizada del spread en la ventana de lookback
    vol_realizada = r.diff().rolling(ventana, min_periods=ventana).std()
    # "Mediana anual" aproximada con una ventana expansiva, usando solo datos pasados
    # (evita usar toda la serie de una vez, que incluiría el futuro)
    min_periodos_anual = max(ventana, 24 * 30)
    vol_mediana_hist = vol_realizada.expanding(min_periods=min_periodos_anual).median()

    filtro_vol_ok = vol_realizada <= (vol_mult_max * vol_mediana_hist)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["vol_realizada"] = vol_realizada
    out["vol_mediana_hist"] = vol_mediana_hist
    out["filtro_vol_ok"] = filtro_vol_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, vol_mult_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, vol_mult_max)
    z = ind["z"]
    filtro_vol_ok = ind["filtro_vol_ok"].fillna(False)

    z_valid = z.notna()

    cond_barato = (z < -umbral_entrada) & filtro_vol_ok & z_valid
    cond_caro = (z > umbral_entrada) & filtro_vol_ok & z_valid
    cond_neutro = (z.abs() < umbral_salida) & z_valid

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    cond_barato_arr = cond_barato.to_numpy()
    cond_caro_arr = cond_caro.to_numpy()
    cond_neutro_arr = cond_neutro.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if cond_barato_arr[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cond_caro_arr[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if cond_neutro_arr[i] or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if cond_neutro_arr[i] or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto