import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "zin": (0.5, 2.5, "float"),
    "zstop": (2.0, 5.0, "float"),
    "H": (10, 60, "int"),
    "k_std": (0.5, 1.5, "float"),
}


def _spread_frame(df_a, df_b, ventana):
    ventana = int(round(ventana))

    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()

    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    spread = np.log(close_a) - np.log(close_b)

    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - spread_mean) / spread_std
    z = z.replace([np.inf, -np.inf], np.nan)

    # Ventana larga (fija como múltiplo de la ventana principal, no es un
    # parámetro libre adicional) para estimar el nivel "normal" de la
    # desviación típica del spread y detectar compresión.
    ventana_larga = max(ventana * 4, ventana + 1)
    std_avg_long = spread_std.rolling(window=ventana_larga, min_periods=ventana).mean()

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["std_avg_long"] = std_avg_long
    return out


def indicators(df_a, df_b, ventana, zin, zstop, H, k_std):
    frame = _spread_frame(df_a, df_b, ventana)

    frame["zin"] = zin
    frame["zstop"] = zstop
    frame["H"] = H
    frame["std_floor"] = k_std * frame["std_avg_long"]
    frame["std_floor_ok"] = frame["spread_std"] > frame["std_floor"]

    return frame


def generate_signals(df_a, df_b, ventana, zin, zstop, H, k_std):
    frame = _spread_frame(df_a, df_b, ventana)
    idx = frame.index
    n = len(idx)

    H = int(round(H))

    z = frame["z"].to_numpy()
    spread_std = frame["spread_std"].to_numpy()
    std_floor = (k_std * frame["std_avg_long"]).to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        if math.isnan(zi):
            continue

        std_ok = (not math.isnan(spread_std[i])) and (not math.isnan(std_floor[i])) \
            and (spread_std[i] > std_floor[i])

        if state == 0:
            if std_ok and zi < -zin:
                entradas_largo[i] = True
                state = 1
                bars_in_pos = 0
            elif std_ok and zi > zin:
                entradas_corto[i] = True
                state = -1
                bars_in_pos = 0

        elif state == 1:
            bars_in_pos += 1
            exit_zero = zi >= 0.0
            exit_stop = zi <= -zstop
            exit_time = bars_in_pos >= H
            if exit_zero or exit_stop or exit_time:
                salidas_largo[i] = True
                state = 0
                bars_in_pos = 0

        elif state == -1:
            bars_in_pos += 1
            exit_zero = zi <= 0.0
            exit_stop = zi >= zstop
            exit_time = bars_in_pos >= H
            if exit_zero or exit_stop or exit_time:
                salidas_corto[i] = True
                state = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto