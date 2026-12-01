import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (10, 60, "int"),
    "umbral_disloc": (0.10, 0.80, "float"),
    "disloc_min": (1.0, 4.0, "float"),
    "hold_max": (4, 48, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df_a, df_b, n_atr, umbral_disloc, disloc_min, hold_max):
    idx = df_a.index

    tr_a = _true_range(df_a)
    tr_b = _true_range(df_b)

    atr_a = tr_a.rolling(n_atr, min_periods=n_atr).mean()
    atr_b = tr_b.rolling(n_atr, min_periods=n_atr).mean()

    rng_rel_a = tr_a / atr_a
    rng_rel_b = tr_b / atr_b

    rng_diff = rng_rel_a - rng_rel_b  # >0 => A se expandio mas; <0 => B se expandio mas

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    log_ratio = log_a - log_b

    bar_change = log_ratio.diff()

    typical_move = bar_change.abs().rolling(n_atr, min_periods=n_atr).mean()

    disloc_z = bar_change / typical_move.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["tr_a"] = tr_a
    out["tr_b"] = tr_b
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["rng_rel_a"] = rng_rel_a
    out["rng_rel_b"] = rng_rel_b
    out["rng_diff"] = rng_diff
    out["log_ratio"] = log_ratio
    out["bar_change"] = bar_change
    out["typical_move"] = typical_move
    out["disloc_z"] = disloc_z

    return out


def generate_signals(df_a, df_b, n_atr, umbral_disloc, disloc_min, hold_max):
    ind = indicators(df_a, df_b, n_atr, umbral_disloc, disloc_min, hold_max)
    idx = df_a.index
    n = len(idx)

    rng_diff = ind["rng_diff"]
    disloc_z = ind["disloc_z"]
    bar_change = ind["bar_change"]

    valid = rng_diff.notna() & disloc_z.notna()

    # Caso "barato" (largo spread): B sufrio expansion aislada de rango
    # (rng_rel_b >> rng_rel_a, es decir rng_diff <= -umbral_disloc)
    # y el log-ratio salto a favor de btc (bar_change > 0) de forma extrema.
    cheap = valid & (rng_diff <= -umbral_disloc) & (bar_change > 0) & (disloc_z >= disloc_min)

    # Caso "caro" (corto spread): A (btc) sufrio expansion aislada de rango
    # (rng_rel_a >> rng_rel_b, rng_diff >= umbral_disloc)
    # y el log-ratio salto a favor de btc (bar_change > 0) tambien seria el
    # caso simetrico invertido: aqui btc se dislocó al alza de forma aislada,
    # encareciendo el spread -> se vende.
    expensive = valid & (rng_diff >= umbral_disloc) & (bar_change < 0) & (disloc_z <= -disloc_min)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    log_ratio_vals = ind["log_ratio"].values
    bar_change_vals = bar_change.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values

    position = 0  # 0 flat, 1 largo, -1 corto
    entry_bar_idx = -1
    entry_log_ratio = np.nan
    half_target_level = np.nan  # nivel de log_ratio que marca recuperacion de la mitad

    for i in range(n):
        if position == 0:
            if cheap_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                entry_bar_idx = i
                entry_log_ratio = log_ratio_vals[i]
                disloc_amount = bar_change_vals[i]  # >0
                half_target_level = entry_log_ratio - 0.5 * disloc_amount
            elif expensive_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                entry_bar_idx = i
                entry_log_ratio = log_ratio_vals[i]
                disloc_amount = bar_change_vals[i]  # <0
                half_target_level = entry_log_ratio - 0.5 * disloc_amount
        elif position == 1:
            bars_held = i - entry_bar_idx
            if log_ratio_vals[i] <= half_target_level or bars_held >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                entry_bar_idx = -1
                entry_log_ratio = np.nan
                half_target_level = np.nan
        elif position == -1:
            bars_held = i - entry_bar_idx
            if log_ratio_vals[i] >= half_target_level or bars_held >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                entry_bar_idx = -1
                entry_log_ratio = np.nan
                half_target_level = np.nan

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto