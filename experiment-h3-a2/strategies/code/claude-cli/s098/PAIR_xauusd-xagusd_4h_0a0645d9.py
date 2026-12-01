import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (100, 600, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "vol_n": (10, 60, "int"),
    "max_hold": (20, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, vol_n, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Spread en escala logarítmica: log(oro/plata)
    log_ratio = np.log(close_a / close_b)

    # Media y desviación móviles de ventana larga (sin usar datos futuros)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv

    # Volatilidad realizada de xagusd (la pata ilíquida) sobre vol_n barras
    log_ret_b = np.log(close_b / close_b.shift(1))
    vol_xag = log_ret_b.rolling(window=vol_n, min_periods=vol_n).std()

    # Mediana de esa volatilidad sobre la misma ventana larga del z-score
    vol_xag_mediana = vol_xag.rolling(window=ventana, min_periods=ventana).median()

    filtro_dispersion = vol_xag > vol_xag_mediana

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_xag"] = vol_xag
    out["vol_xag_mediana"] = vol_xag_mediana
    out["filtro_dispersion"] = filtro_dispersion
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, vol_n, max_hold):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, vol_n, max_hold)

    z = ind["z"]
    filtro = ind["filtro_dispersion"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filtro_vals = filtro.to_numpy()
    valid = ~np.isnan(z_vals)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]
        fi = bool(filtro_vals[i])

        if posicion == 0:
            if fi and zi <= -umbral_z:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif fi and zi >= umbral_z:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) <= z_salida or barras_en_posicion >= max_hold:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) <= z_salida or barras_en_posicion >= max_hold:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto