import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "q_min": (0.3, 1.2, "float"),
    "hold_max": (10, 150, "int"),
}

# Instrumentos: df_a = ndx, df_b = sp500 (mismo orden que "Instrumentos: ndx, sp500")
# "Largo" del spread = comprar ndx (A) y vender sp500 (B).
# "Corto" del spread = vender ndx (A) y comprar sp500 (B).


def _sesion_contado_us(index):
    # Horario aproximado de contado NYSE/Nasdaq: 09:30 - 16:00, hora local del dato.
    h, m = index.hour, index.minute
    despues_apertura = (h > 9) | ((h == 9) & (m >= 30))
    antes_cierre = (h < 16) | ((h == 16) & (m == 0))
    return despues_apertura & antes_cierre


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, q_min, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    r = np.log(close_a) - np.log(close_b)

    # Media y desviación móviles de barras YA CERRADAS: shift(1) excluye la barra
    # en curso del cálculo de sus propios estadísticos de referencia.
    r_mean = r.rolling(ventana, min_periods=ventana).mean().shift(1)
    r_std = r.rolling(ventana, min_periods=ventana).std().shift(1)

    z = (r - r_mean) / r_std

    n_ref = ventana * 5
    min_periods_ref = max(10, n_ref // 3)
    sigma_ref_median = r_std.rolling(n_ref, min_periods=min_periods_ref).median()
    sigma_ratio = r_std / sigma_ref_median
    sigma_min = q_min * sigma_ref_median

    in_session = pd.Series(_sesion_contado_us(r.index), index=r.index)

    out = pd.DataFrame(
        {
            "r": r,
            "r_mean": r_mean,
            "r_std": r_std,
            "z": z,
            "sigma_ref_median": sigma_ref_median,
            "sigma_ratio": sigma_ratio,
            "sigma_min": sigma_min,
            "in_session": in_session,
        },
        index=r.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, q_min, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, q_min, hold_max)

    z = ind["z"]
    sigma_ratio = ind["sigma_ratio"]
    in_session = ind["in_session"].fillna(False)

    valid = z.notna() & sigma_ratio.notna() & in_session

    filtro_liquidez = sigma_ratio > q_min

    long_entry_raw = (valid & (z < -umbral_entrada) & filtro_liquidez).fillna(False).to_numpy()
    short_entry_raw = (valid & (z > umbral_entrada) & filtro_liquidez).fillna(False).to_numpy()

    long_exit_raw = (z >= -umbral_salida).fillna(False).to_numpy()
    short_exit_raw = (z <= umbral_salida).fillna(False).to_numpy()

    n = len(z)
    idx = z.index

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barra_entrada = -1

    for t in range(n):
        if posicion == 0:
            if long_entry_raw[t]:
                posicion = 1
                barra_entrada = t
                entradas_largo[t] = True
            elif short_entry_raw[t]:
                posicion = -1
                barra_entrada = t
                entradas_corto[t] = True
        elif posicion == 1:
            barras_en_pos = t - barra_entrada
            if long_exit_raw[t] or barras_en_pos >= hold_max:
                salidas_largo[t] = True
                posicion = 0
                barra_entrada = -1
        elif posicion == -1:
            barras_en_pos = t - barra_entrada
            if short_exit_raw[t] or barras_en_pos >= hold_max:
                salidas_corto[t] = True
                posicion = 0
                barra_entrada = -1

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto