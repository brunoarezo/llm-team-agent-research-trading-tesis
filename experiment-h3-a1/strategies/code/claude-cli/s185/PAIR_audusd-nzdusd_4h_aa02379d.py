import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ret": (6, 40, "int"),        # ventana del retorno acumulado (barras de 4h)
    "n_std": (20, 150, "int"),      # ventana para la desviación típica del diferencial
    "k_entrada": (1.0, 3.0, "float"),   # umbral de entrada en desviaciones típicas
    "k_salida": (0.0, 1.0, "float"),    # banda interior de salida en desviaciones típicas
    "hold_max": (10, 80, "int"),        # barras máximas en posición
}


def indicators(df_a, df_b, n_ret, n_std, k_entrada, k_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Retorno logarítmico acumulado de n_ret barras (usa solo close actual y pasado)
    ret_a = np.log(close_a).diff(n_ret)
    ret_b = np.log(close_b).diff(n_ret)

    # Diferencial de retornos acumulados
    d = ret_a - ret_b

    # Desviación típica móvil del diferencial (solo pasado)
    std_d = d.rolling(window=n_std, min_periods=n_std).std()

    upper = k_entrada * std_d
    lower = -k_entrada * std_d
    exit_upper = k_salida * std_d
    exit_lower = -k_salida * std_d

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "d": d,
            "std_d": std_d,
            "upper": upper,
            "lower": lower,
            "exit_upper": exit_upper,
            "exit_lower": exit_lower,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_ret, n_std, k_entrada, k_salida, hold_max):
    ind = indicators(df_a, df_b, n_ret, n_std, k_entrada, k_salida, hold_max)

    d = ind["d"].values
    lower = ind["lower"].values
    upper = ind["upper"].values
    exit_lower = ind["exit_lower"].values
    exit_upper = ind["exit_upper"].values
    valid = ind["std_d"].notna().values

    n = len(d)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo spread (largo A / corto B), -1 = corto spread
    entry_idx = -1

    for i in range(n):
        if not valid[i]:
            continue

        if state == 0:
            if d[i] < lower[i]:
                state = 1
                entry_idx = i
                entradas_largo[i] = True
            elif d[i] > upper[i]:
                state = -1
                entry_idx = i
                entradas_corto[i] = True

        elif state == 1:
            bars_held = i - entry_idx
            if d[i] >= exit_lower[i] or bars_held >= hold_max:
                salidas_largo[i] = True
                state = 0
                entry_idx = -1

        elif state == -1:
            bars_held = i - entry_idx
            if d[i] <= exit_upper[i] or bars_held >= hold_max:
                salidas_corto[i] = True
                state = 0
                entry_idx = -1

    idx = df_a.index
    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto