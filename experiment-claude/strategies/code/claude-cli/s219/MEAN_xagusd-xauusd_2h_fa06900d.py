import pandas as pd
import numpy as np

# Constantes fijas, deliberadamente NO incluidas como parámetros libres:
# - N_RET: horizonte del retorno logarítmico usado para medir el impulso conjunto.
# - BETA_FIJA: beta histórica plata/oro en espacio de retornos (no se optimiza
#   por ventana móvil, para no ajustar el ratio y así medir exceso de CORTO
#   plazo respecto a la beta, nunca desviación de un nivel a la deriva).
N_RET = 1
BETA_FIJA = 1.7

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "k_exc": (1.0, 3.0, "float"),
    "k_ancla": (0.5, 3.0, "float"),
    "k_stop": (2.5, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n_z, k_exc, k_ancla, k_stop, hold_max):
    # df_a = xagusd, df_b = xauusd
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].reindex(close_a.index).astype(float)

    ret_a = np.log(close_a / close_a.shift(N_RET))
    ret_b = np.log(close_b / close_b.shift(N_RET))

    exceso = ret_a - BETA_FIJA * ret_b
    std_exceso = exceso.rolling(window=int(n_z), min_periods=int(n_z)).std(ddof=0)
    z = exceso / std_exceso

    std_ret_b = ret_b.rolling(window=int(n_z), min_periods=int(n_z)).std(ddof=0)
    ancla_ratio = ret_b.abs() / std_ret_b

    out = pd.DataFrame(index=close_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["exceso"] = exceso
    out["std_exceso"] = std_exceso
    out["z"] = z
    out["std_ret_b"] = std_ret_b
    out["ancla_ratio"] = ancla_ratio
    return out


def generate_signals(df_a, df_b, n_z, k_exc, k_ancla, k_stop, hold_max):
    ind = indicators(df_a, df_b, n_z, k_exc, k_ancla, k_stop, hold_max)

    # Copias explícitas a arrays de numpy NUEVOS y escribibles: nunca se
    # escribe sobre los datos internos de un DataFrame/Series de pandas.
    z = np.asarray(ind["z"].to_numpy(), dtype=float).copy()
    ancla_ratio = np.asarray(ind["ancla_ratio"].to_numpy(), dtype=float).copy()
    n = len(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    hold_max_int = int(hold_max)
    k_exc_f = float(k_exc)
    k_ancla_f = float(k_ancla)
    k_stop_f = float(k_stop)

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        ai = ancla_ratio[i]

        if np.isnan(zi) or np.isnan(ai):
            continue

        if state == 0:
            # Spread barato: comprar xagusd, vender xauusd -> largo el spread.
            if zi <= -k_exc_f and ai < k_ancla_f:
                state = 1
                bars_in_pos = 0
                entradas_largo[i] = True
            # Spread caro: vender xagusd, comprar xauusd -> corto el spread.
            elif zi >= k_exc_f and ai < k_ancla_f:
                state = -1
                bars_in_pos = 0
                entradas_corto[i] = True

        elif state == 1:
            bars_in_pos += 1
            if zi >= 0.0 or zi <= -k_stop_f or bars_in_pos >= hold_max_int:
                salidas_largo[i] = True
                state = 0
                bars_in_pos = 0

        elif state == -1:
            bars_in_pos += 1
            if zi <= 0.0 or zi >= k_stop_f or bars_in_pos >= hold_max_int:
                salidas_corto[i] = True
                state = 0
                bars_in_pos = 0

    idx = ind.index
    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto