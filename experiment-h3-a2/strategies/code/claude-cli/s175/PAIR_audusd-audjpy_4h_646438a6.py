import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _log_spread(df_a, df_b):
    close_a = df_a["close"]
    close_b = df_b["close"]
    common_index = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[common_index]
    close_b = close_b.loc[common_index]
    spread = np.log(close_b) - np.log(close_a)
    return spread


def indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max):
    spread = _log_spread(df_a, df_b)

    media = spread.rolling(window=z_win, min_periods=z_win).mean()
    desviacion = spread.rolling(window=z_win, min_periods=z_win).std()

    zscore = (spread - media) / desviacion.replace(0, np.nan)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max)
    zscore = ind["zscore"]

    n = len(zscore)
    idx = zscore.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.values

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_posicion = 0

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            # Sin dato válido de z-score todavía (ventana incompleta): no operar.
            if estado != 0:
                barras_en_posicion += 1
            continue

        if estado == 0:
            if z < -z_entry:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_posicion = 0
            elif z > z_entry:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_posicion = 0
        elif estado == 1:
            barras_en_posicion += 1
            if abs(z) < z_exit or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_posicion = 0
        elif estado == -1:
            barras_en_posicion += 1
            if abs(z) < z_exit or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto