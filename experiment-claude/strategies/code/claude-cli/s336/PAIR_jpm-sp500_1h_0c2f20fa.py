import pandas as pd
import numpy as np

PARAM_SPACE = {
    "norm_len": (10, 80, "int"),
    "z_len": (20, 150, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _log_spread(df_a, df_b, norm_len):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    norm_a = log_a - log_a.shift(norm_len)
    norm_b = log_b - log_b.shift(norm_len)
    spread = norm_a - norm_b
    return spread


def indicators(df_a, df_b, norm_len, z_len, z_in, z_out, hold_max):
    spread = _log_spread(df_a, df_b, norm_len)
    mean = spread.rolling(z_len).mean()
    std = spread.rolling(z_len).std()
    z = (spread - mean) / std
    spread_prev = spread.shift(1)
    turning_up = spread > spread_prev
    turning_down = spread < spread_prev

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["spread_prev"] = spread_prev
    out["turning_up"] = turning_up
    out["turning_down"] = turning_down
    return out


def generate_signals(df_a, df_b, norm_len, z_len, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, norm_len, z_len, z_in, z_out, hold_max)
    z = ind["z"]
    turning_up = ind["turning_up"]
    turning_down = ind["turning_down"]

    valid = z.notna()

    entradas_largo = valid & (z < -z_in) & turning_up
    entradas_corto = valid & (z > z_in) & turning_down

    # Aseguramos exclusividad mutua (por construcción ya lo son, z no puede
    # ser simultáneamente < -z_in y > z_in, pero se refuerza explícitamente).
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    z_abs = z.abs()
    salida_recomposicion = valid & (z_abs < z_out)
    salida_stop = valid & (z_abs > (z_in + z_out) / 2 + z_in) if False else valid & (z_abs > z_in)  # placeholder, se recalcula abajo

    # z_stop se define de forma independiente y mayor que z_in, garantizando
    # que actúe como corte de régimen y no se solape con la entrada normal.
    z_stop = z_in + (z_in - z_out) + 1.0
    salida_stop = valid & (z_abs > z_stop)

    # Salida por tiempo máximo en posición: se calcula contando barras desde
    # la última entrada activa, usando solo información pasada (sin shift negativo).
    n = len(z)
    barras_en_largo = np.zeros(n, dtype=int)
    barras_en_corto = np.zeros(n, dtype=int)
    en_largo = False
    en_corto = False
    contador_largo = 0
    contador_corto = 0
    sal_largo_tiempo = np.zeros(n, dtype=bool)
    sal_corto_tiempo = np.zeros(n, dtype=bool)

    ent_largo_arr = entradas_largo.to_numpy()
    ent_corto_arr = entradas_corto.to_numpy()
    sal_recomp_arr = salida_recomposicion.to_numpy()
    sal_stop_arr = salida_stop.to_numpy()

    for i in range(n):
        if en_largo:
            contador_largo += 1
            if sal_recomp_arr[i] or sal_stop_arr[i] or contador_largo >= hold_max:
                sal_largo_tiempo[i] = True
                en_largo = False
                contador_largo = 0
        if en_corto:
            contador_corto += 1
            if sal_recomp_arr[i] or sal_stop_arr[i] or contador_corto >= hold_max:
                sal_corto_tiempo[i] = True
                en_corto = False
                contador_corto = 0

        if not en_largo and ent_largo_arr[i]:
            en_largo = True
            contador_largo = 0
        if not en_corto and ent_corto_arr[i]:
            en_corto = True
            contador_corto = 0

    salidas_largo = pd.Series(sal_largo_tiempo, index=z.index)
    salidas_corto = pd.Series(sal_corto_tiempo, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto