import numpy as np
import pandas as pd

# La estrategia opera sobre el par (xagusd, xauusd):
#   df_a -> xagusd (plata)
#   df_b -> xauusd (oro)
# "Largo" del spread = comprar xagusd / vender xauusd.
# "Corto" del spread = vender xagusd / comprar xauusd.

# Filtro de liquidez fijo (sesión europea + americana, hora UTC de la barra
# horaria). No es un parámetro libre: es una condición estructural del
# instrumento (fuera de esa ventana el spread de xagusd es demasiado ancho),
# no un grado de libertad a optimizar.
SESSION_START_HOUR = 7
SESSION_END_HOUR = 21

PARAM_SPACE = {
    "ventana": (2, 12, "int"),        # k: barras para el retorno acumulado
    "vol_n": (10, 60, "int"),         # ventana de la desvest del impulso
    "d_in": (0.5, 3.0, "float"),      # umbral de entrada en dz
    "hold_max": (3, 30, "int"),       # barras máximas en posición
}


def _compute_core(df_a, df_b, ventana, vol_n):
    """Índice común y magnitudes continuas base (sin lookahead)."""
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # retornos log acumulados de las últimas `ventana` barras cerradas
    r_ag = log_a - log_a.shift(ventana)   # plata (xagusd)
    r_au = log_b - log_b.shift(ventana)   # oro   (xauusd)

    d = r_ag - r_au
    std_d = d.rolling(window=vol_n, min_periods=vol_n).std(ddof=0)
    dz = d / std_d

    hour = pd.Series(idx.hour, index=idx)
    en_sesion = (hour >= SESSION_START_HOUR) & (hour <= SESSION_END_HOUR)

    return idx, r_ag, r_au, d, std_d, dz, en_sesion


def indicators(df_a, df_b, ventana, vol_n, d_in, hold_max):
    idx, r_ag, r_au, d, std_d, dz, en_sesion = _compute_core(df_a, df_b, ventana, vol_n)

    out = pd.DataFrame(index=idx)
    out["r_ag"] = r_ag
    out["r_au"] = r_au
    out["d"] = d
    out["std_d"] = std_d
    out["dz"] = dz
    out["en_sesion"] = en_sesion
    out["umbral_sup"] = d_in
    out["umbral_inf"] = -d_in
    return out


def generate_signals(df_a, df_b, ventana, vol_n, d_in, hold_max):
    idx, r_ag, r_au, d, std_d, dz, en_sesion = _compute_core(df_a, df_b, ventana, vol_n)

    n = len(idx)
    # Arrays propios y con escritura habilitada (nada de vistas de pandas):
    # evita el "assignment destination is read-only" del intento anterior.
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    dz_vals = dz.to_numpy(copy=True)
    sesion_vals = en_sesion.to_numpy(copy=True)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        z = dz_vals[i]
        if np.isnan(z):
            continue

        if position == 0:
            if sesion_vals[i] and z < -d_in:
                entradas_largo[i] = True
                position = 1
                entry_bar = i
            elif sesion_vals[i] and z > d_in:
                entradas_corto[i] = True
                position = -1
                entry_bar = i
        elif position == 1:
            cruzo_cero = z >= 0.0
            venc_hold = (i - entry_bar) >= hold_max
            if cruzo_cero or venc_hold:
                salidas_largo[i] = True
                position = 0
                entry_bar = -1
        elif position == -1:
            cruzo_cero = z <= 0.0
            venc_hold = (i - entry_bar) >= hold_max
            if cruzo_cero or venc_hold:
                salidas_corto[i] = True
                position = 0
                entry_bar = -1

    entradas_largo_s = pd.Series(entradas_largo, index=idx)
    salidas_largo_s = pd.Series(salidas_largo, index=idx)
    entradas_corto_s = pd.Series(entradas_corto, index=idx)
    salidas_corto_s = pd.Series(salidas_corto, index=idx)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s