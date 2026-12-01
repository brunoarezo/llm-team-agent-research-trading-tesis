import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "corr_n": (20, 150, "int"),
}

MAX_BARS = 60
CORR_MIN = 0.5


def indicators(df_a, df_b, ma_n, z_entrada, z_salida, z_stop, corr_n):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    spread_mean = spread.rolling(ma_n, min_periods=ma_n).mean()
    spread_std = spread.rolling(ma_n, min_periods=ma_n).std()

    z = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    corr = ret_a.rolling(corr_n, min_periods=corr_n).corr(ret_b)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["corr"] = corr

    return out


def generate_signals(df_a, df_b, ma_n, z_entrada, z_salida, z_stop, corr_n):
    ind = indicators(df_a, df_b, ma_n, z_entrada, z_salida, z_stop, corr_n)
    z = ind["z"]
    corr = ind["corr"]

    valid = z.notna() & corr.notna()
    calidad_ok = corr > CORR_MIN

    entradas_largo = valid & calidad_ok & (z < -z_entrada)
    entradas_corto = valid & calidad_ok & (z > z_entrada)

    dentro_banda = z.abs() < z_salida
    stop_hit = z.abs() > z_stop

    salidas_largo = valid & (dentro_banda | stop_hit)
    salidas_corto = valid & (dentro_banda | stop_hit)

    # Por tiempo: contar barras desde la última entrada, para cada lado,
    # sin usar información futura (solo estado acumulado hacia adelante).
    n = len(z)
    bars_since_long_entry = np.full(n, np.nan)
    bars_since_short_entry = np.full(n, np.nan)

    en_largo = False
    en_corto = False
    contador_largo = 0
    contador_corto = 0

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_largo_arr = salidas_largo.to_numpy()
    salidas_corto_arr = salidas_corto.to_numpy()

    forzar_salida_largo = np.zeros(n, dtype=bool)
    forzar_salida_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            contador_largo += 1
            if contador_largo >= MAX_BARS:
                forzar_salida_largo[i] = True
        if en_corto:
            contador_corto += 1
            if contador_corto >= MAX_BARS:
                forzar_salida_corto[i] = True

        if en_largo and (salidas_largo_arr[i] or forzar_salida_largo[i]):
            en_largo = False
            contador_largo = 0
        if en_corto and (salidas_corto_arr[i] or forzar_salida_corto[i]):
            en_corto = False
            contador_corto = 0

        if (not en_largo) and (not en_corto) and entradas_largo_arr[i]:
            en_largo = True
            contador_largo = 0
        elif (not en_largo) and (not en_corto) and entradas_corto_arr[i]:
            en_corto = True
            contador_corto = 0

    salidas_largo = salidas_largo | pd.Series(forzar_salida_largo, index=z.index)
    salidas_corto = salidas_corto | pd.Series(forzar_salida_corto, index=z.index)

    # Exclusividad estricta entre las cuatro señales en la misma barra.
    entradas_corto = entradas_corto & ~entradas_largo
    salidas_largo = salidas_largo & ~entradas_largo
    salidas_corto = salidas_corto & ~entradas_corto

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto