import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "n_reciente": (1, 10, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_win, z_entrada, n_reciente, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    desviacion = log_ratio.rolling(window=z_win, min_periods=z_win).std()

    z = (log_ratio - media) / desviacion.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z

    return out


def generate_signals(df_a, df_b, z_win, z_entrada, n_reciente, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entrada, n_reciente, hold_max)
    z = ind["z"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    # Condición de dislocación bruta (sin exigir "reciente" todavía)
    barato = z_vals < -z_entrada
    caro = z_vals > z_entrada
    dentro_banda = (~np.isnan(z_vals)) & (np.abs(z_vals) < z_entrada)

    # "Reciente": en las n_reciente barras anteriores a la actual (sin incluirla)
    # el z-score estuvo dentro de la banda (no había dislocación ya activa),
    # es decir el cruce del umbral ocurrió dentro de esa ventana reciente.
    estuvo_dentro_reciente = np.zeros(n, dtype=bool)
    for i in range(n):
        ini = max(0, i - n_reciente)
        ventana_prev = dentro_banda[ini:i]
        if ventana_prev.size > 0:
            estuvo_dentro_reciente[i] = ventana_prev.any()

    dislocacion_barato_reciente = barato & estuvo_dentro_reciente
    dislocacion_caro_reciente = caro & estuvo_dentro_reciente

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 1:
            barras_en_pos += 1
            if zi >= 0 or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= 0 or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if dislocacion_barato_reciente[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif dislocacion_caro_reciente[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto