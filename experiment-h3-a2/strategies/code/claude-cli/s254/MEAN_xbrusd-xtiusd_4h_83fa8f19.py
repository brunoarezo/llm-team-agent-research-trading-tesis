import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "asym_min": (0.5, 0.9, "float"),
    "hold_max": (10, 100, "int"),
}

# Ventana fija (no tunable) para medir asimetría de movimiento entre patas:
# 6 barras de 4h = 1 día natural. No es un parámetro libre porque su papel
# (horizonte de comparación de patas) es fijo por diseño, no una perilla
# que deba optimizarse; los 5 parámetros libres ya cubren umbral, ventana
# de z-score, salida, filtro de asimetría y tiempo máximo en posición.
_ASYM_WIN = 6


def _prepare(df_a, df_b):
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)
    valid = a.notna() & b.notna()
    return a[valid], b[valid]


def indicators(df_a, df_b, z_window, z_entry, z_exit, asym_min, hold_max):
    a, b = _prepare(df_a, df_b)

    log_a = np.log(a)
    log_b = np.log(b)
    spread = log_a - log_b

    spread_mean = spread.rolling(z_window, min_periods=z_window).mean()
    spread_std = spread.rolling(z_window, min_periods=z_window).std()
    z = (spread - spread_mean) / spread_std

    d_br = (log_a - log_a.shift(_ASYM_WIN)).abs()
    d_wti = (log_b - log_b.shift(_ASYM_WIN)).abs()
    denom = d_br + d_wti
    asymmetry = (np.maximum(d_br, d_wti) / denom).fillna(0.5)

    z_stop = z_entry * 1.5

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "z": z,
            "d_br": d_br,
            "d_wti": d_wti,
            "asymmetry": asymmetry,
            "z_entry_level": z_entry,
            "z_exit_level": z_exit,
            "z_stop_level": z_stop,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, asym_min, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, asym_min, hold_max)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = ind["z"].to_numpy()
    asym_vals = ind["asymmetry"].to_numpy()
    z_stop = z_entry * 1.5

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zt = z_vals[i]
        at = asym_vals[i]

        if position == 0:
            # Comparaciones con NaN son False en numpy/pandas, así que
            # las barras de calentamiento (z o asimetría aún no definidos)
            # simplemente no disparan entrada: ningún look-ahead, solo
            # ausencia de señal hasta tener ventana completa.
            if zt < -z_entry and at > asym_min:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zt > z_entry and at > asym_min:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                # (a) reversión a banda, (b) tiempo máximo, (c) stop por ampliación
                if bars_in_pos >= hold_max or zt > -z_exit or zt < -z_stop:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            else:
                if bars_in_pos >= hold_max or zt < z_exit or zt > z_stop:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto