import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (60, 400, "int"),
    "k_entry": (1.5, 5.0, "float"),
    "k_exit": (0.2, 1.5, "float"),
    "hold_max": (10, 150, "int"),
    "drift_cap": (0.2, 2.0, "float"),
}


def _core(df_a, df_b, lookback, k_entry, k_exit, hold_max, drift_cap):
    idx = df_a.index
    close_a = df_a["close"]
    close_b = df_b["close"]

    d = close_a - close_b

    min_p = max(5, lookback // 4)
    nivel = d.rolling(lookback, min_periods=min_p).median()
    dispersion = d.rolling(lookback, min_periods=min_p).std(ddof=0)

    # Estabilidad del nivel: cuanto ha cambiado en las ultimas lookback/4 barras
    drift_win = max(2, lookback // 4)
    nivel_prev = nivel.shift(drift_win)
    nivel_drift = (nivel - nivel_prev).abs()

    dispersion_safe = dispersion.replace(0.0, np.nan)

    zscore = (d - nivel) / dispersion_safe
    drift_ratio = nivel_drift / dispersion_safe

    return d, nivel, dispersion, nivel_drift, drift_ratio, zscore, dispersion_safe


def indicators(df_a, df_b, lookback, k_entry, k_exit, hold_max, drift_cap):
    d, nivel, dispersion, nivel_drift, drift_ratio, zscore, _ = _core(
        df_a, df_b, lookback, k_entry, k_exit, hold_max, drift_cap
    )

    out = pd.DataFrame(index=df_a.index)
    out["diferencial"] = d
    out["nivel_estructural"] = nivel
    out["dispersion"] = dispersion
    out["nivel_drift"] = nivel_drift
    out["drift_ratio"] = drift_ratio
    out["zscore"] = zscore
    out["banda_baja"] = nivel - k_entry * dispersion
    out["banda_alta"] = nivel + k_entry * dispersion
    out["banda_exit_baja"] = nivel - k_exit * dispersion
    out["banda_exit_alta"] = nivel + k_exit * dispersion
    return out


def generate_signals(df_a, df_b, lookback, k_entry, k_exit, hold_max, drift_cap):
    d, nivel, dispersion, nivel_drift, drift_ratio, zscore, dispersion_safe = _core(
        df_a, df_b, lookback, k_entry, k_exit, hold_max, drift_cap
    )

    idx = df_a.index
    n = len(idx)

    valid = nivel.notna() & dispersion.notna() & (dispersion > 0) & drift_ratio.notna()
    nivel_estable = drift_ratio <= drift_cap

    barato = valid & nivel_estable & (d <= (nivel - k_entry * dispersion))
    caro = valid & nivel_estable & (d >= (nivel + k_entry * dispersion))

    dentro_banda_exit = valid & ((d - nivel).abs() <= (k_exit * dispersion))

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    barato_arr = barato.to_numpy()
    caro_arr = caro.to_numpy()
    exit_ok_arr = dentro_banda_exit.to_numpy()

    posicion = 0  # 0 plano, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if exit_ok_arr[i] or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if exit_ok_arr[i] or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if barato_arr[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_arr[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo_s = pd.Series(entradas_largo, index=idx)
    salidas_largo_s = pd.Series(salidas_largo, index=idx)
    entradas_corto_s = pd.Series(entradas_corto, index=idx)
    salidas_corto_s = pd.Series(salidas_corto, index=idx)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s