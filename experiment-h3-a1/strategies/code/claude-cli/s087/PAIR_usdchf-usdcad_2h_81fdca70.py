import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 80, "int"),
    "anchor_n": (100, 500, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _spread_zscore(df_a, df_b, vol_n, anchor_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    # Desviación típica corta (para normalizar el spread)
    vol_n = max(int(vol_n), 2)
    rolling_std = spread.rolling(window=vol_n, min_periods=vol_n).std()
    rolling_std = rolling_std.replace(0.0, np.nan)

    # Ancla robusta y lenta: mediana móvil larga (no una media que persigue la deriva)
    anchor_n = max(int(anchor_n), vol_n + 1)
    anchor_median = spread.rolling(window=anchor_n, min_periods=anchor_n).median()

    zscore = (spread - anchor_median) / rolling_std

    return spread, rolling_std, anchor_median, zscore


def indicators(df_a, df_b, vol_n, anchor_n, z_entry, z_exit, hold_max):
    spread, rolling_std, anchor_median, zscore = _spread_zscore(df_a, df_b, vol_n, anchor_n)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["rolling_std"] = rolling_std
    out["anchor_median"] = anchor_median
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, vol_n, anchor_n, z_entry, z_exit, hold_max):
    _, _, _, zscore = _spread_zscore(df_a, df_b, vol_n, anchor_n)

    n = len(zscore)
    idx = zscore.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_entry = float(z_entry)
    z_exit = float(z_exit)
    hold_max = max(int(hold_max), 1)

    z_vals = zscore.to_numpy()

    # Estado: 0 = plano, 1 = largo el spread, -1 = corto el spread
    state = 0
    bars_in_pos = 0

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            # Sin dato válido: no se puede evaluar, mantenemos estado sin señales nuevas
            if state != 0:
                bars_in_pos += 1
            continue

        if state == 0:
            # Buscar entrada: spread barato -> largo, spread caro -> corto
            if z <= -z_entry:
                entradas_largo.iloc[i] = True
                state = 1
                bars_in_pos = 0
            elif z >= z_entry:
                entradas_corto.iloc[i] = True
                state = -1
                bars_in_pos = 0
        elif state == 1:
            bars_in_pos += 1
            if z >= -z_exit or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            if z <= z_exit or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto