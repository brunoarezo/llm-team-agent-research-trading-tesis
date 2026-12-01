import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}

_VENTANA_FILTRO = 200


def _spread_zscore(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std(ddof=1)
    z = (spread - media) / sigma

    sigma_mediana200 = sigma.rolling(window=_VENTANA_FILTRO, min_periods=_VENTANA_FILTRO).median()
    filtro_vol = sigma > sigma_mediana200

    out = pd.DataFrame(index=idx)
    out["log_usdjpy"] = log_a
    out["log_eurjpy"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["sigma_mediana200"] = sigma_mediana200
    out["filtro_vol"] = filtro_vol
    return out


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    return _spread_zscore(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = _spread_zscore(df_a, df_b, ventana)
    idx = ind.index
    n = len(idx)

    z_arr = ind["z"].to_numpy(copy=True)
    filtro_arr = ind["filtro_vol"].to_numpy(copy=True)

    long_entry = np.zeros(n, dtype=bool)
    long_exit = np.zeros(n, dtype=bool)
    short_entry = np.zeros(n, dtype=bool)
    short_exit = np.zeros(n, dtype=bool)

    position = 0
    bars_in_pos = 0

    for i in range(n):
        zi = z_arr[i]
        valido = not np.isnan(zi)

        if position == 0:
            if valido and bool(filtro_arr[i]):
                if zi < -entry_z:
                    long_entry[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > entry_z:
                    short_entry[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            salir = False
            if valido and abs(zi) < exit_z:
                salir = True
            if bars_in_pos >= hold_max:
                salir = True
            if salir:
                if position == 1:
                    long_exit[i] = True
                else:
                    short_exit[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(long_entry, index=idx)
    salidas_largo = pd.Series(long_exit, index=idx)
    entradas_corto = pd.Series(short_entry, index=idx)
    salidas_corto = pd.Series(short_exit, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto