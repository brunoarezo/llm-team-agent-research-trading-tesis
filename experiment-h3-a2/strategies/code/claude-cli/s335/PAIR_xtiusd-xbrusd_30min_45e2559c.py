import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (60, 400, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "speed_bars": (2, 20, "int"),
    "speed_min": (0.1, 2.0, "float"),
}


def _spread_zscore(df_a, df_b, z_win):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    r = np.log(close_a) - np.log(close_b)

    media = r.rolling(window=z_win, min_periods=z_win).mean()
    desvio = r.rolling(window=z_win, min_periods=z_win).std()

    z = (r - media) / desvio

    return r, media, desvio, z


def indicators(df_a, df_b, z_win, z_entry, z_exit, speed_bars, speed_min):
    r, media, desvio, z = _spread_zscore(df_a, df_b, z_win)

    z_change = z - z.shift(speed_bars)

    out = pd.DataFrame(index=r.index)
    out["spread"] = r
    out["media_movil"] = media
    out["desvio_movil"] = desvio
    out["zscore"] = z
    out["z_change"] = z_change
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, speed_bars, speed_min):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, speed_bars, speed_min)

    z = ind["zscore"]
    z_change = ind["z_change"]

    valido = z.notna() & z_change.notna()

    dislocacion_rapida_abajo = z_change < -speed_min
    dislocacion_rapida_arriba = z_change > speed_min

    entradas_largo = valido & (z < -z_entry) & dislocacion_rapida_abajo
    entradas_corto = valido & (z > z_entry) & dislocacion_rapida_arriba

    # Exclusividad: si por algún borde coinciden, se descartan ambas
    solapadas = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapadas
    entradas_corto = entradas_corto & ~solapadas

    salidas_largo = valido & (z > -z_exit)
    salidas_corto = valido & (z < z_exit)

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto