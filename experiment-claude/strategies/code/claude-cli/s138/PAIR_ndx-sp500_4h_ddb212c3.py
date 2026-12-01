import pandas as pd
import numpy as np

PARAM_SPACE = {
    "look": (20, 200, "int"),
    "std_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "min_d": (0.5, 5.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, look, std_win, z_entry, min_d, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = close_a / close_a.shift(look) - 1.0
    ret_b = close_b / close_b.shift(look) - 1.0

    # d = retorno acumulado de ndx (b) menos el de sp500 (a), en puntos porcentuales
    d = (ret_b - ret_a) * 100.0

    media = d.rolling(std_win).mean()
    desv = d.rolling(std_win).std()

    z = (d - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["abs_d"] = d.abs()

    return out


def generate_signals(df_a, df_b, look, std_win, z_entry, min_d, hold_max):
    ind = indicators(df_a, df_b, look, std_win, z_entry, min_d, hold_max)
    z = ind["z"]
    abs_d = ind["abs_d"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    abs_d_vals = abs_d.values

    valid = ~np.isnan(z_vals)
    amplitud_ok = valid & (abs_d_vals >= min_d)

    # Condiciones crudas de entrada
    entra_largo_raw = amplitud_ok & (z_vals <= -z_entry)
    entra_corto_raw = amplitud_ok & (z_vals >= z_entry)

    # Cruce de cero para salida por reversión: signo de z cambia respecto a la barra anterior
    z_prev = np.roll(z_vals, 1)
    z_prev[0] = np.nan
    cruce_cero = valid & (~np.isnan(z_prev)) & (
        ((z_prev > 0) & (z_vals <= 0)) | ((z_prev < 0) & (z_vals >= 0))
    )

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if entra_largo_raw[i]:
                posicion = 1
                barras_en_pos = 1
                el[i] = True
            elif entra_corto_raw[i]:
                posicion = -1
                barras_en_pos = 1
                ec[i] = True
        else:
            barras_en_pos += 1
            salir = cruce_cero[i] or (barras_en_pos >= hold_max)
            if salir:
                if posicion == 1:
                    sl[i] = True
                else:
                    sc[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo[:] = el
    salidas_largo[:] = sl
    entradas_corto[:] = ec
    salidas_corto[:] = sc

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto