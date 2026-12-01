import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (2.5, 5.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a - log_b

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    sigma = r.rolling(window=ventana, min_periods=ventana).std()

    media_prev = media.shift(1)
    sigma_prev = sigma.shift(1)
    r_prev = r.shift(1)

    z = (r_prev - media_prev) / sigma_prev.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max)
    z = ind["z"]

    high_a = df_a["high"]
    low_a = df_a["low"]
    close_a = df_a["close"]

    high_a_prev = high_a.shift(1)
    low_a_prev = low_a.shift(1)
    close_a_prev1 = close_a.shift(1)
    close_a_prev2 = close_a.shift(2)

    # confirmación: la barra previa de aapl no cerró en su propio mínimo
    # (evita comprar/vender en caída/subida libre dentro de esa barra)
    no_caida_libre = close_a_prev1 > low_a_prev
    no_subida_libre = close_a_prev1 < high_a_prev

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & no_caida_libre.notna() & no_subida_libre.notna()

    cond_largo_in = valid & (z < -entry_z) & no_caida_libre
    cond_corto_in = valid & (z > entry_z) & no_subida_libre

    position = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    z_vals = z.values
    cond_largo_vals = cond_largo_in.values
    cond_corto_vals = cond_corto_in.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if position == 1:
            barras_en_posicion += 1
            salir = False
            if not np.isnan(zi):
                if abs(zi) <= exit_z:
                    salir = True
                elif zi <= -stop_z:
                    salir = True
            if not salir and barras_en_posicion >= hold_max:
                salir = True
            if salir:
                sl[i] = True
                position = 0
                barras_en_posicion = 0
        elif position == -1:
            barras_en_posicion += 1
            salir = False
            if not np.isnan(zi):
                if abs(zi) <= exit_z:
                    salir = True
                elif zi >= stop_z:
                    salir = True
            if not salir and barras_en_posicion >= hold_max:
                salir = True
            if salir:
                sc[i] = True
                position = 0
                barras_en_posicion = 0

        if position == 0:
            if cond_largo_vals[i]:
                el[i] = True
                position = 1
                barras_en_posicion = 0
            elif cond_corto_vals[i]:
                ec[i] = True
                position = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto