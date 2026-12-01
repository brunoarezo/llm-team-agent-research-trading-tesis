import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_stop": (2.5, 6.0, "float"),
    "hold_max": (5, 60, "int"),
    "deriva_max": (0.1, 2.0, "float"),
}


def _calcular_ratio(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    r = np.log(close_a) - np.log(close_b)
    m = r.rolling(window=ventana, min_periods=ventana).mean()
    sd = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - m) / sd

    # Deriva: cuánto se movió la media en los últimos `ventana` cierres,
    # normalizada por la dispersión actual. m.shift(ventana) solo usa
    # información ya cerrada (desplazamiento positivo, hacia el pasado).
    m_lag = m.shift(ventana)
    deriva = (m - m_lag).abs() / sd

    out = pd.DataFrame({"r": r, "m": m, "sd": sd, "z": z, "deriva": deriva}, index=idx)
    return out


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_stop, hold_max, deriva_max):
    return _calcular_ratio(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_stop, hold_max, deriva_max):
    ind = _calcular_ratio(df_a, df_b, ventana)
    idx = ind.index

    z_vals = ind["z"].to_numpy()
    deriva_vals = ind["deriva"].to_numpy()
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0
    z_prev = np.nan

    for i in range(n):
        zi = z_vals[i]
        di = deriva_vals[i]
        filtro_ok = np.isfinite(zi) and np.isfinite(di) and (di < deriva_max)

        if posicion == 0:
            if filtro_ok and zi < -umbral_entrada:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif filtro_ok and zi > umbral_entrada:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1

            cruzo_cero = False
            if np.isfinite(z_prev) and np.isfinite(zi):
                if posicion == 1 and z_prev < 0.0 and zi >= 0.0:
                    cruzo_cero = True
                elif posicion == -1 and z_prev > 0.0 and zi <= 0.0:
                    cruzo_cero = True

            dislocado = np.isfinite(zi) and abs(zi) > umbral_stop
            agotado = barras_en_pos >= hold_max

            if cruzo_cero or dislocado or agotado:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

        z_prev = zi

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto