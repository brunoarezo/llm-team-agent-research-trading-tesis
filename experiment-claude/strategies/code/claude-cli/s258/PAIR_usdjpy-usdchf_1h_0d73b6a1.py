import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "min_dev": (0.5, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _compute_core(df_a, df_b, z_window, min_dev):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean = spread.rolling(z_window, min_periods=z_window).mean()
    std = spread.rolling(z_window, min_periods=z_window).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    dev_abs = (spread - mean).abs()

    # ATR normalizado del spread: rango absoluto barra a barra del propio spread,
    # suavizado con la misma ventana que el z-score para no añadir un parámetro extra.
    spread_range = spread.diff().abs()
    atr_spread = spread_range.rolling(z_window, min_periods=z_window).mean()

    amplitude_ok = dev_abs > (min_dev * atr_spread)

    return spread, mean, std, z, dev_abs, atr_spread, amplitude_ok


def indicators(df_a, df_b, z_window, z_entrada, z_salida, min_dev, hold_max):
    spread, mean, std, z, dev_abs, atr_spread, amplitude_ok = _compute_core(
        df_a, df_b, z_window, min_dev
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["dev_abs"] = dev_abs
    out["atr_spread"] = atr_spread
    out["amplitude_ok"] = amplitude_ok
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, z_window, z_entrada, z_salida, min_dev, hold_max):
    spread, mean, std, z, dev_abs, atr_spread, amplitude_ok = _compute_core(
        df_a, df_b, z_window, min_dev
    )

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    amp_vals = amplitude_ok.to_numpy()

    entradas_largo_np = np.zeros(n, dtype=bool)
    salidas_largo_np = np.zeros(n, dtype=bool)
    entradas_corto_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]
        amp = amp_vals[i]

        if np.isnan(zv):
            continue

        if position == 0:
            if zv < -z_entrada and amp:
                entradas_largo_np[i] = True
                position = 1
                bars_in_pos = 0
            elif zv > z_entrada and amp:
                entradas_corto_np[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zv) < z_salida or bars_in_pos >= hold_max:
                salidas_largo_np[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zv) < z_salida or bars_in_pos >= hold_max:
                salidas_corto_np[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo_np, index=idx)
    salidas_largo = pd.Series(salidas_largo_np, index=idx)
    entradas_corto = pd.Series(entradas_corto_np, index=idx)
    salidas_corto = pd.Series(salidas_corto_np, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto