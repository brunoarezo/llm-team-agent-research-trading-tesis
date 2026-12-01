import numpy as np
import pandas as pd
import math

# Ventana horaria de sesion (hora UTC del cierre de la barra), fija por diseno:
# entrada solo en el tramo de cobertura corporativa / fixing europeo,
# cierre forzado antes de que empiece la sesion asiatica (poca profundidad en eurgbp).
H_INI = 7      # hora UTC minima para evaluar entradas
H_FIN = 10     # hora UTC maxima para evaluar entradas
H_CIERRE = 20  # hora UTC a partir de la cual se fuerza el cierre de cualquier posicion abierta

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # lookback (en barras de 1h) para media/desv. del ratio
    "z_entry": (1.0, 3.0, "float"),   # umbral de entrada en desviaciones tipicas
    "z_exit": (0.0, 1.5, "float"),    # umbral de salida por reversion (|z| por debajo de esto)
    "disp_min": (0.0005, 0.02, "float"),  # dispersion minima (sigma/media) para operar
    "hold_max": (2, 12, "int"),       # maximo de barras en posicion
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, disp_min, hold_max):
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    sigma = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / sigma
    disp = sigma / media

    hour = pd.Series(df_a.index.hour, index=df_a.index)
    in_entry_window = (hour >= H_INI) & (hour <= H_FIN)
    before_close = hour < H_CIERRE

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "sigma": sigma,
            "z": z,
            "disp": disp,
            "hour": hour.astype(float),
            "in_entry_window": in_entry_window.astype(float),
            "before_close": before_close.astype(float),
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, disp_min, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, disp_min, hold_max)

    n = len(df_a)
    idx = df_a.index

    z = ind["z"].to_numpy()
    disp = ind["disp"].to_numpy()
    in_entry_window = ind["in_entry_window"].to_numpy().astype(bool)
    before_close = ind["before_close"].to_numpy().astype(bool)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        di = disp[i]
        zi_valid = not np.isnan(zi)
        di_valid = not np.isnan(di)

        if position == 0:
            if zi_valid and di_valid and in_entry_window[i] and di > disp_min:
                if zi < -z_entry:
                    entries_long[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_entry:
                    entries_short[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = False

            if zi_valid and abs(zi) < z_exit:
                exit_now = True
            if bars_in_pos >= hold_max:
                exit_now = True
            if not before_close[i]:
                exit_now = True

            if exit_now:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto