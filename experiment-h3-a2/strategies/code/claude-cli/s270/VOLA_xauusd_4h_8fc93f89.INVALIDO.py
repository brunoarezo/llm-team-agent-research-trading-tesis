import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (5, 20, "int"),
    "n_largo": (30, 100, "int"),
    "k_contraccion": (0.4, 0.95, "float"),
    "k_stop": (1.0, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_corto, n_largo, k_contraccion, k_stop, hold_max):
    rango = df["high"] - df["low"]
    rango_corto = rango.rolling(n_corto).mean()
    rango_largo = rango.rolling(n_largo).mean()
    ratio_rango = rango_corto / rango_largo
    ma_close_largo = df["close"].rolling(n_largo).mean()
    ma_close_corto = df["close"].rolling(n_corto).mean()
    max_high_corto = df["high"].rolling(n_corto).max()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_corto"] = rango_corto
    out["rango_largo"] = rango_largo
    out["ratio_rango"] = ratio_rango
    out["ma_close_largo"] = ma_close_largo
    out["ma_close_corto"] = ma_close_corto
    out["max_high_corto"] = max_high_corto
    return out


def generate_signals(df, n_corto, n_largo, k_contraccion, k_stop, hold_max):
    ind = indicators(df, n_corto, n_largo, k_contraccion, k_stop, hold_max)

    # Condiciones evaluadas con valores de la barra anterior YA CERRADA
    ratio_prev = ind["ratio_rango"].shift(1)
    ma_largo_prev = ind["ma_close_largo"].shift(1)
    close_prev = df["close"].shift(1)
    max_high_corto_prev = ind["max_high_corto"].shift(1)

    cond_contraccion = ratio_prev < k_contraccion
    cond_estructura_alcista = close_prev > ma_largo_prev
    # Resolución al alza: el close de la barra ACTUAL supera el máximo de las
    # n_corto barras PREVIAS (excluyendo la actual), usando el máximo ya shifteado
    cond_resolucion = df["close"] > max_high_corto_prev

    entries = (cond_contraccion & cond_estructura_alcista & cond_resolucion).fillna(False)

    # --- Salidas ---
    ma_corto = ind["ma_close_corto"]
    cond_salida_impulso = df["close"] < ma_corto

    rango_largo_actual = ind["rango_largo"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan
    stop_nivel = np.nan
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    salida_impulso_arr = cond_salida_impulso.to_numpy()
    rango_largo_arr = rango_largo_actual.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = False

            if bool(salida_impulso_arr[i]):
                salir = True
            elif not np.isnan(stop_nivel) and close_arr[i] < stop_nivel:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True

            if salir:
                exits_arr[i] = True
                en_posicion = False
                precio_entrada = np.nan
                stop_nivel = np.nan
                barras_en_posicion = 0
                # permitir reentrada en la misma barra si la señal lo indica
                if entries_arr[i]:
                    en_posicion = True
                    precio_entrada = close_arr[i]
                    rl = rango_largo_arr[i]
                    stop_nivel = precio_entrada - k_stop * rl if not np.isnan(rl) else np.nan
                    barras_en_posicion = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                precio_entrada = close_arr[i]
                rl = rango_largo_arr[i]
                stop_nivel = precio_entrada - k_stop * rl if not np.isnan(rl) else np.nan
                barras_en_posicion = 0
            else:
                entries_arr[i] = False

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits