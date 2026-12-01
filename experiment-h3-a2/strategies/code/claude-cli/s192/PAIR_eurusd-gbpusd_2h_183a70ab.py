import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (log_ratio - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    idx = df_a.index

    z = ind["z"]
    z_prev = z.shift(1)

    cruce_abajo = (z < -umbral_entrada) & (z_prev >= -umbral_entrada)
    cruce_arriba = (z > umbral_entrada) & (z_prev <= umbral_entrada)

    # Copias escribibles: nunca mutar arrays derivados de .values/.to_numpy()
    # sin copiar primero, para evitar el error "assignment destination is read-only".
    z_vals = z.to_numpy(copy=True)
    ent_largo_arr = cruce_abajo.to_numpy(copy=True)
    ent_corto_arr = cruce_arriba.to_numpy(copy=True)

    n = len(z_vals)
    sal_largo_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)

    pos = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        acted = False

        if pos == 1:
            bars_in_pos += 1
            reversion = (not np.isnan(zi)) and (abs(zi) < umbral_salida)
            if reversion or bars_in_pos >= hold_max:
                sal_largo_arr[i] = True
                pos = 0
                bars_in_pos = 0
                acted = True
        elif pos == -1:
            bars_in_pos += 1
            reversion = (not np.isnan(zi)) and (abs(zi) < umbral_salida)
            if reversion or bars_in_pos >= hold_max:
                sal_corto_arr[i] = True
                pos = 0
                bars_in_pos = 0
                acted = True

        if pos == 0 and not acted:
            if ent_largo_arr[i]:
                pos = 1
                bars_in_pos = 0
            elif ent_corto_arr[i]:
                pos = -1
                bars_in_pos = 0
            else:
                ent_largo_arr[i] = False
                ent_corto_arr[i] = False
        else:
            # Ya en posición (o se acaba de cerrar esta misma barra):
            # no se admite una nueva entrada en la misma barra.
            ent_largo_arr[i] = False
            ent_corto_arr[i] = False

    entradas_largo = pd.Series(ent_largo_arr, index=idx)
    salidas_largo = pd.Series(sal_largo_arr, index=idx)
    entradas_corto = pd.Series(ent_corto_arr, index=idx)
    salidas_corto = pd.Series(sal_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto