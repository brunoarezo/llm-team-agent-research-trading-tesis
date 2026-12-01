import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "stop_z": (2.5, 6.0, "float"),
    "max_hold": (10, 150, "int"),
    "shock_thresh": (0.3, 2.0, "float"),
}

_SHOCK_BARS = 3  # ventana fija (en barras) para medir la abrupción del movimiento


def indicators(df_a, df_b, ventana, entry_z, stop_z, max_hold, shock_thresh):
    spread = np.log(df_a["close"]) - np.log(df_b["close"])
    media = spread.rolling(ventana).mean()
    desvio = spread.rolling(ventana).std()
    zscore = (spread - media) / desvio
    shock = (zscore - zscore.shift(_SHOCK_BARS)).abs()

    return pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desvio": desvio,
            "zscore": zscore,
            "shock": shock,
        },
        index=spread.index,
    )


def generate_signals(df_a, df_b, ventana, entry_z, stop_z, max_hold, shock_thresh):
    ind = indicators(df_a, df_b, ventana, entry_z, stop_z, max_hold, shock_thresh)
    z = ind["zscore"]
    shock = ind["shock"]

    idx = z.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    shock_vals = shock.to_numpy()
    n = len(z_vals)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        shocki = shock_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            hubo_shock = (not np.isnan(shocki)) and (shocki > shock_thresh)
            if hubo_shock and zi < -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif hubo_shock and zi > entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
            continue

        bars_in_pos += 1

        if position == 1:
            salir = (zi >= 0.0) or (zi < -stop_z) or (bars_in_pos >= max_hold)
            if salir:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            salir = (zi <= 0.0) or (zi > stop_z) or (bars_in_pos >= max_hold)
            if salir:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto