import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # ventana de la media/desv. movil del z-score
    "umbral_z": (1.0, 3.0, "float"),  # umbral de entrada en valor absoluto del z-score
    "k": (2, 20, "int"),              # barras del retorno log acumulado
    "exit_z": (0.1, 0.8, "float"),    # umbral de salida por reversion a cero
    "hold_max": (5, 60, "int"),       # barras maximas en posicion
}


def indicators(df_a, df_b, ventana, umbral_z, k, exit_z, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # retorno log acumulado en k barras de cada pata (sin usar datos futuros)
    ret_a = log_a - log_a.shift(k)
    ret_b = log_b - log_b.shift(k)

    # eurusd y usdchf son casi opuestos: la suma deberia oscilar en torno a 0
    r = ret_a + ret_b

    media_r = r.rolling(window=ventana, min_periods=ventana).mean()
    sigma_r = r.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    sigma_r_safe = sigma_r.replace(0.0, np.nan)

    z = (r - media_r) / sigma_r_safe

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["r"] = r
    out["media_r"] = media_r
    out["sigma_r"] = sigma_r
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, k, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, k, exit_z, hold_max)

    # copiamos a un array numpy nuevo (siempre escribible) para evitar
    # trabajar sobre vistas de solo lectura de pandas/numpy
    z_vals = np.array(ind["z"].to_numpy(), dtype=float, copy=True)
    n = z_vals.shape[0]

    long_entries = np.zeros(n, dtype=bool)
    long_exits = np.zeros(n, dtype=bool)
    short_entries = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi <= -umbral_z:
                long_entries[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= umbral_z:
                short_entries[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            revertido = abs(zi) < exit_z
            agotado = bars_in_pos >= hold_max

            if position == 1 and (revertido or agotado):
                long_exits[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (revertido or agotado):
                short_exits[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(long_entries, index=df_a.index, dtype=bool)
    salidas_largo = pd.Series(long_exits, index=df_a.index, dtype=bool)
    entradas_corto = pd.Series(short_entries, index=df_a.index, dtype=bool)
    salidas_corto = pd.Series(short_exits, index=df_a.index, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto