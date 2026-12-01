import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (10, 150, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (5, 300, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=z_win, min_periods=z_win).mean()
    desviacion = spread.rolling(window=z_win, min_periods=z_win).std(ddof=0)
    desviacion_segura = desviacion.replace(0, np.nan)
    z = (spread - media) / desviacion_segura

    out = pd.DataFrame(
        {
            "log_audjpy": log_a,
            "log_eurjpy": log_b,
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max)
    z = ind["z"]
    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zt = z_vals[i]
        if np.isnan(zt):
            continue

        if state == 0:
            if zt <= -z_entry:
                entradas_largo.iloc[i] = True
                state = 1
                bars_in_pos = 0
            elif zt >= z_entry:
                entradas_corto.iloc[i] = True
                state = -1
                bars_in_pos = 0
        elif state == 1:
            bars_in_pos += 1
            if abs(zt) <= z_exit or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            if abs(zt) <= z_exit or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto