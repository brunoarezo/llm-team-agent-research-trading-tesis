import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (2, 8, "int"),
    "k_desv": (0.5, 3.0, "float"),
    "ventana_n": (10, 60, "int"),
    "n_bajistas": (1, 6, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_barras, k_desv, ventana_n, n_bajistas, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    ret_1b = close.pct_change()

    # retorno acumulado de las ultimas n_barras barras cerradas (sin incluir la actual de forma adelantada)
    ret_acum_n = close.pct_change(n_barras)

    # desviacion tipica de los retornos de n_barras barras, medida sobre una ventana movil
    std_ret_n = ret_acum_n.rolling(ventana_n).std()

    umbral_caida = -k_desv * std_ret_n

    # conteo de barras bajistas dentro de la ventana de n_barras (incluida la barra actual)
    bajista = (close < open_).astype(int)
    n_bajistas_ventana = bajista.rolling(n_barras).sum()

    # posicion del cierre dentro del rango de la barra (0 = cierre en minimo, 1 = cierre en maximo)
    rango = (high - low).replace(0, np.nan)
    pos_cierre = (close - low) / rango

    sma_n = close.rolling(ventana_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_1b"] = ret_1b
    out["ret_acum_n"] = ret_acum_n
    out["std_ret_n"] = std_ret_n
    out["umbral_caida"] = umbral_caida
    out["n_bajistas_ventana"] = n_bajistas_ventana
    out["pos_cierre"] = pos_cierre
    out["sma_n"] = sma_n
    return out


def generate_signals(df, n_barras, k_desv, ventana_n, n_bajistas, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, n_barras, k_desv, ventana_n, n_bajistas, hold_max)

    cond_caida = ind["ret_acum_n"] < ind["umbral_caida"]
    cond_bajistas = ind["n_bajistas_ventana"] >= n_bajistas
    cond_no_minimo = ind["pos_cierre"] > 0.3

    entries = (cond_caida & cond_bajistas & cond_no_minimo).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    sma_arr = ind["sma_n"].to_numpy()

    for i in entry_idx:
        low_entrada = low_arr[i]
        limite = min(i + hold_max, n - 1)
        salida_idx = None
        for j in range(i + 1, limite + 1):
            if close_arr[j] < low_entrada:
                salida_idx = j
                break
            if not np.isnan(sma_arr[j]) and close_arr[j] > sma_arr[j]:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite
        exits.iloc[salida_idx] = True

    return entries, exits