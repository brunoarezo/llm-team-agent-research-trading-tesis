import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 80, "int"),
    "vol_min": (0.3, 1.5, "float"),
}


def indicators(df_a, df_b, z_n, z_entrada, z_salida, hold_max, vol_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) + np.log(close_b)

    media = log_spread.rolling(window=z_n, min_periods=z_n).mean()
    desviacion = log_spread.rolling(window=z_n, min_periods=z_n).std()

    z_score = (log_spread - media) / desviacion.replace(0, np.nan)

    vol_mediana = desviacion.rolling(window=200, min_periods=200).median()
    vol_ok = desviacion > (vol_min * vol_mediana)

    out = pd.DataFrame(index=close_a.index)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z_score"] = z_score
    out["vol_mediana"] = vol_mediana
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, hold_max, vol_min):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, hold_max, vol_min)
    z = ind["z_score"]
    z_prev = z.shift(1)
    vol_ok = ind["vol_ok"].fillna(False)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    entrada_largo_raw = np.zeros(n, dtype=bool)
    entrada_corto_raw = np.zeros(n, dtype=bool)

    for i in range(n):
        zv = z_vals[i]
        zp = z_prev_vals[i]
        if np.isnan(zv) or np.isnan(zp):
            continue
        if not vol_ok_vals[i]:
            continue
        # cruce hacia abajo del umbral negativo -> spread barato -> largo
        if zp >= -z_entrada and zv < -z_entrada:
            entrada_largo_raw[i] = True
        # cruce hacia arriba del umbral positivo -> spread caro -> corto
        elif zp <= z_entrada and zv > z_entrada:
            entrada_corto_raw[i] = True

    posicion = 0  # 0 = plano, 1 = largo, -1 = corto
    barras_en_posicion = 0

    for i in range(n):
        zv = z_vals[i]

        if posicion == 1:
            barras_en_posicion += 1
            salir = False
            if not np.isnan(zv) and zv >= -z_salida:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
                continue

        elif posicion == -1:
            barras_en_posicion += 1
            salir = False
            if not np.isnan(zv) and zv <= z_salida:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
                continue

        if posicion == 0:
            if entrada_largo_raw[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif entrada_corto_raw[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto