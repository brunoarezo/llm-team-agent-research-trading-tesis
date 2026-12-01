import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_window": (20, 200, "int"),
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "overlap_start": (13, 16, "int"),
    "overlap_len": (2, 5, "int"),
}


def _spread_z(df_a, df_b, beta_window, z_window):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    cov = ret_a.rolling(beta_window).cov(ret_b)
    var_b = ret_b.rolling(beta_window).var()
    beta = cov / var_b

    spread = log_a - beta * log_b

    mean = spread.rolling(z_window).mean()
    std = spread.rolling(z_window).std()
    z = (spread - mean) / std

    return beta, spread, mean, std, z


def indicators(df_a, df_b, beta_window, z_window, z_entry, overlap_start, overlap_len):
    beta, spread, mean, std, z = _spread_z(df_a, df_b, beta_window, z_window)

    hour = pd.Series(df_a.index.hour, index=df_a.index)
    overlap_end = overlap_start + overlap_len
    in_overlap = (hour >= overlap_start) & (hour < overlap_end)

    out = pd.DataFrame(index=df_a.index)
    out["beta"] = beta
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["z"] = z
    out["in_overlap"] = in_overlap
    return out


def generate_signals(df_a, df_b, beta_window, z_window, z_entry, overlap_start, overlap_len):
    ind = indicators(df_a, df_b, beta_window, z_window, z_entry, overlap_start, overlap_len)
    z = ind["z"]
    in_overlap = ind["in_overlap"]

    valid = z.notna()

    long_cond = (z < -z_entry) & in_overlap & valid
    short_cond = (z > z_entry) & in_overlap & valid
    exit_cond = (z.abs() < 0.4) & valid
    # Un giro directo de una dirección a la contraria: forzar salida en la
    # misma barra en la que se cumpliría la condición de entrada opuesta,
    # para que nunca se solapen entrada larga y entrada corta ni se salte
    # la salida de la posición abierta antes de invertir.
    reversal_to_short = short_cond
    reversal_to_long = long_cond

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    idx = df_a.index
    for i in range(n):
        if not valid.iloc[i]:
            continue

        z_i = z.iloc[i]
        if pd.isna(z_i):
            continue

        want_long = bool(long_cond.iloc[i])
        want_short = bool(short_cond.iloc[i])
        want_exit = bool(exit_cond.iloc[i])

        if position == 1:
            hold_expired = False  # hold_max se aplica más abajo con parámetro
            if want_exit or want_short:
                salidas_largo.iloc[i] = True
                position = 0
                entry_bar = -1
                # si el giro es directo a corto, abrir corto en la misma barra
                if want_short:
                    entradas_corto.iloc[i] = True
                    position = -1
                    entry_bar = i
        elif position == -1:
            if want_exit or want_long:
                salidas_corto.iloc[i] = True
                position = 0
                entry_bar = -1
                if want_long:
                    entradas_largo.iloc[i] = True
                    position = 1
                    entry_bar = i
        else:
            if want_long and not want_short:
                entradas_largo.iloc[i] = True
                position = 1
                entry_bar = i
            elif want_short and not want_long:
                entradas_corto.iloc[i] = True
                position = -1
                entry_bar = i

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto