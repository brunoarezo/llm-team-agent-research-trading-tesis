import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
    "vol_min": (0.3, 1.5, "float"),
}


def _compute_core(df_a, df_b, ventana):
    idx = df_a.index
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].reindex(idx).astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - spread_mean) / spread_std

    # mediana histórica causal de la desviación (solo pasado + barra actual)
    std_median = spread_std.expanding(min_periods=ventana).median()

    return log_a, log_b, spread, spread_mean, spread_std, zscore, std_median


def indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max, vol_min):
    log_a, log_b, spread, spread_mean, spread_std, zscore, std_median = _compute_core(
        df_a, df_b, ventana
    )

    vol_filtro = spread_std > (vol_min * std_median)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_media"] = spread_mean
    out["spread_std"] = spread_std
    out["std_mediana"] = std_median
    out["zscore"] = zscore
    out["vol_filtro"] = vol_filtro.astype(float)
    out["umbral_entrada"] = float(z_entry)
    out["umbral_salida"] = float(z_exit)
    out["hold_max_barras"] = float(hold_max)

    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, hold_max, vol_min):
    idx = df_a.index
    _, _, _, _, spread_std, zscore, std_median = _compute_core(df_a, df_b, ventana)

    vol_filtro = (spread_std > (vol_min * std_median)).to_numpy()
    z = zscore.to_numpy()

    n = len(idx)
    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        zt = z[i]
        vf = vol_filtro[i]

        zt_valid = not math.isnan(zt)
        long_cond = zt_valid and vf and (zt < -z_entry)
        short_cond = zt_valid and vf and (zt > z_entry)
        exit_cond = zt_valid and (abs(zt) < z_exit)

        if position == 0:
            if long_cond:
                entradas_largo[i] = True
                position = 1
                entry_bar = i
            elif short_cond:
                entradas_corto[i] = True
                position = -1
                entry_bar = i
        elif position == 1:
            bars_held = i - entry_bar
            if exit_cond or bars_held >= hold_max:
                salidas_largo[i] = True
                position = 0
                entry_bar = -1
        elif position == -1:
            bars_held = i - entry_bar
            if exit_cond or bars_held >= hold_max:
                salidas_corto[i] = True
                position = 0
                entry_bar = -1

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto