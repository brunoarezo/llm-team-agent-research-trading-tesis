import pandas as pd
import numpy as np
import math

# Estrategia de reversión de par: ratio = usdchf.close * eurusd.close (proxy
# del cruce eurchf). Cuando el ratio se aleja demasiado de su media (z-score
# extremo) y además hay expansión conjunta de volatilidad en ambas patas
# (movimiento real que revertir, no ruido plano), se abre el spread en el
# sentido contrario a la desviación, esperando la reversión hacia la media.
#
# df_a = usdchf, df_b = eurusd (orden declarado en "Instrumentos").
#
# "Largo el spread" = comprar A (usdchf) y vender B (eurusd).
# "Corto el spread" = vender A (usdchf) y comprar B (eurusd).

PARAM_SPACE = {
    "n_z": (10, 60, "int"),        # ventana del z-score del ratio (2h -> ~1-5 días)
    "z_in": (1.0, 3.0, "float"),   # umbral de entrada del z-score
    "z_out": (0.0, 1.5, "float"),  # umbral de salida del z-score
    "hold_max": (5, 60, "int"),    # nº máximo de barras en la operación
}


def indicators(df_a, df_b, n_z, z_in, z_out, hold_max):
    ratio = df_a["close"] * df_b["close"]

    ratio_mean = ratio.rolling(n_z).mean()
    ratio_std = ratio.rolling(n_z).std()
    zscore = (ratio - ratio_mean) / ratio_std

    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()
    std_a = ret_a.rolling(n_z).std()
    std_b = ret_b.rolling(n_z).std()
    joint_std = (std_a + std_b) / 2.0

    long_window = n_z * 3
    joint_std_median = joint_std.rolling(long_window).median()

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["ratio_mean"] = ratio_mean
    out["ratio_std"] = ratio_std
    out["zscore"] = zscore
    out["joint_std"] = joint_std
    out["joint_std_median"] = joint_std_median
    out["expansion_ok"] = (joint_std > joint_std_median).astype(float)

    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, hold_max)
    z = ind["zscore"]
    expansion_ok = ind["joint_std"] > ind["joint_std_median"]
    valid = z.notna() & ind["joint_std"].notna() & ind["joint_std_median"].notna()

    raw_entrada_largo = (z < -z_in) & expansion_ok & valid
    raw_entrada_corto = (z > z_in) & expansion_ok & valid

    n = len(z)
    pos_arange = np.arange(n)

    # Barras transcurridas desde la última entrada larga/corta, calculadas de
    # forma causal (solo con información hasta la barra actual: ffill del
    # índice de la última entrada observada).
    entry_long_idx = pd.Series(
        np.where(raw_entrada_largo.values, pos_arange, np.nan), index=z.index
    ).ffill()
    bars_since_long = pos_arange - entry_long_idx.values

    entry_short_idx = pd.Series(
        np.where(raw_entrada_corto.values, pos_arange, np.nan), index=z.index
    ).ffill()
    bars_since_short = pos_arange - entry_short_idx.values

    salida_tiempo_largo = pd.Series(bars_since_long >= hold_max, index=z.index)
    salida_tiempo_corto = pd.Series(bars_since_short >= hold_max, index=z.index)

    salida_z_largo = (z >= -z_out) & valid
    salida_z_corto = (z <= z_out) & valid

    entradas_largo = raw_entrada_largo.fillna(False)
    entradas_corto = raw_entrada_corto.fillna(False)
    salidas_largo = (salida_z_largo | salida_tiempo_largo).fillna(False)
    salidas_corto = (salida_z_corto | salida_tiempo_corto).fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto