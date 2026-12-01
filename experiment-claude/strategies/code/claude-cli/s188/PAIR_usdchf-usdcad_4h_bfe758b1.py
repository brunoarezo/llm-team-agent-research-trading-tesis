import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (40, 300, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & z_prev.notna()

    # Entradas: primer cruce del umbral, no mantenimiento
    cruce_abajo = valid & (z <= -entry_z) & (z_prev > -entry_z)
    cruce_arriba = valid & (z >= entry_z) & (z_prev < entry_z)

    entradas_largo = cruce_abajo
    entradas_corto = cruce_arriba

    # Simulación secuencial de estado para salidas por convergencia parcial
    # o por tiempo máximo en posición (necesario porque la salida depende
    # de cuántas barras lleva abierta la posición, no solo del valor actual).
    z_vals = z.to_numpy()
    valid_vals = valid.to_numpy()
    n = len(idx)

    state = 0  # 0 = plano, 1 = largo, -1 = corto
    bars_in_pos = 0

    sal_largo = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)
    ent_largo_arr = entradas_largo.to_numpy().copy()
    ent_corto_arr = entradas_corto.to_numpy().copy()

    for i in range(n):
        if state == 1:
            bars_in_pos += 1
            zt = z_vals[i]
            converge = valid_vals[i] and abs(zt) <= exit_z
            timeout = bars_in_pos >= hold_max
            if converge or timeout:
                sal_largo[i] = True
                state = 0
                bars_in_pos = 0
            # mientras en posición, no se permiten nuevas entradas
            ent_largo_arr[i] = False
            ent_corto_arr[i] = False
        elif state == -1:
            bars_in_pos += 1
            zt = z_vals[i]
            converge = valid_vals[i] and abs(zt) <= exit_z
            timeout = bars_in_pos >= hold_max
            if converge or timeout:
                sal_corto[i] = True
                state = 0
                bars_in_pos = 0
            ent_largo_arr[i] = False
            ent_corto_arr[i] = False
        else:
            if ent_largo_arr[i]:
                state = 1
                bars_in_pos = 0
                ent_corto_arr[i] = False
            elif ent_corto_arr[i]:
                state = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(ent_largo_arr, index=idx)
    entradas_corto = pd.Series(ent_corto_arr, index=idx)
    salidas_largo = pd.Series(sal_largo, index=idx)
    salidas_corto = pd.Series(sal_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto