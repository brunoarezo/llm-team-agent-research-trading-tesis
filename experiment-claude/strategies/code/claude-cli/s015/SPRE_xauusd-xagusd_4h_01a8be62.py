import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 200, "int"),
    "k_acum": (3, 15, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.2, "float"),
    "q_vol": (1.3, 3.5, "float"),
}


def _std_returns(df, ventana):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    vol = log_ret.rolling(ventana, min_periods=ventana).std()
    vol = vol.shift(1)  # la desviación usada para estandarizar la barra actual solo conoce barras cerradas previas
    r_std = log_ret / vol
    return log_ret, r_std


def indicators(df_a, df_b, ventana, k_acum, z_in, z_out, q_vol):
    # df_a = xauusd (oro), df_b = xagusd (plata)
    ventana = int(ventana)
    k_acum = int(k_acum)

    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    log_ret_au, r_au_std = _std_returns(df_a, ventana)
    log_ret_ag, r_ag_std = _std_returns(df_b, ventana)

    diff_std = r_ag_std - r_au_std
    d = diff_std.rolling(k_acum, min_periods=k_acum).sum()

    sigma_d = d.rolling(ventana, min_periods=ventana).std()
    sigma_d = sigma_d.shift(1)  # sigma_d de la barra actual se calcula con historia anterior, no incluye el propio d

    z = d / sigma_d

    # filtro de régimen: volatilidad realizada del oro en las últimas k_acum barras
    # comparada con su mediana de las últimas 'ventana' barras (todo con barras cerradas)
    real_vol_au = log_ret_au.rolling(k_acum, min_periods=k_acum).std()
    median_vol_au = real_vol_au.rolling(ventana, min_periods=ventana).median().shift(1)
    real_vol_au_prev = real_vol_au.shift(1)
    vol_ratio = real_vol_au_prev / median_vol_au

    out = pd.DataFrame(index=idx)
    out["log_ret_au"] = log_ret_au
    out["log_ret_ag"] = log_ret_ag
    out["r_au_std"] = r_au_std
    out["r_ag_std"] = r_ag_std
    out["d"] = d
    out["sigma_d"] = sigma_d
    out["z"] = z
    out["vol_ratio"] = vol_ratio
    out["regime_ok"] = vol_ratio < q_vol

    return out


def generate_signals(df_a, df_b, ventana, k_acum, z_in, z_out, q_vol):
    ventana = int(ventana)
    k_acum = int(k_acum)

    ind = indicators(df_a, df_b, ventana, k_acum, z_in, z_out, q_vol)
    idx = ind.index

    z = ind["z"]
    z_prev = z.shift(1)
    regime_ok = ind["regime_ok"].fillna(False)

    valid = z.notna() & z_prev.notna()

    # Entrada largo spread (comprar plata, vender oro): plata rezagada -> d muy negativo
    entradas_largo = valid & regime_ok & (z < -z_in)

    # Entrada corto spread (vender plata, comprar oro): plata sobrerreacciona -> d muy positivo
    entradas_corto = valid & regime_ok & (z > z_in)

    # nunca ambas a la vez (son mutuamente excluyentes por construcción, pero forzamos por seguridad)
    ambos = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~ambos
    entradas_corto = entradas_corto & ~ambos

    # Salida por reversión: |z| cruza hacia cero por debajo de z_out
    salida_reversion = valid & (z.abs() < z_out)

    # Salida por invalidación: z se amplía más allá de z_stop en dirección adversa.
    # Se define z_stop como una extensión relativa de z_in, sin añadir parámetro libre.
    z_stop = z_in + (3.0 - z_in) * 0.6 if False else z_in * 1.6
    salida_stop_largo = valid & (z < -z_stop)   # d se hace aún más negativo estando largo del spread
    salida_stop_corto = valid & (z > z_stop)    # d se hace aún más positivo estando corto del spread

    n = len(idx)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_reversion_arr = salida_reversion.to_numpy()
    salida_stop_largo_arr = salida_stop_largo.to_numpy()
    salida_stop_corto_arr = salida_stop_corto.to_numpy()

    max_bars = k_acum * 2

    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)
    final_entradas_largo = np.zeros(n, dtype=bool)
    final_entradas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
                final_entradas_largo[i] = True
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0
                final_entradas_corto[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if salida_reversion_arr[i] or salida_stop_largo_arr[i] or barras_en_pos >= max_bars:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salida_reversion_arr[i] or salida_stop_corto_arr[i] or barras_en_pos >= max_bars:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo_final = pd.Series(final_entradas_largo, index=idx)
    salidas_largo_final = pd.Series(salidas_largo, index=idx)
    entradas_corto_final = pd.Series(final_entradas_corto, index=idx)
    salidas_corto_final = pd.Series(salidas_corto, index=idx)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final