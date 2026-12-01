import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "act_window": (10, 80, "int"),
    "deseq_mult": (1.3, 4.5, "float"),
    "ret_min": (0.002, 0.02, "float"),
    "recup_frac": (0.3, 1.2, "float"),
    "hold_max": (2, 25, "int"),
}


def _compute_core(df_a, df_b, act_window):
    # Actividad relativa de cada pata: volumen actual vs media móvil
    # de volumen DESPLAZADA una barra (no incluye la barra actual en el
    # promedio, para no mezclar la propia barra con su referencia).
    vol_a = df_a["volume"].astype(float)
    vol_b = df_b["volume"].astype(float)

    mean_vol_a = vol_a.rolling(act_window, min_periods=act_window).mean().shift(1)
    mean_vol_b = vol_b.rolling(act_window, min_periods=act_window).mean().shift(1)

    act_rel_a = vol_a / mean_vol_a.replace(0.0, np.nan)
    act_rel_b = vol_b / mean_vol_b.replace(0.0, np.nan)

    desequilibrio = act_rel_a / act_rel_b.replace(0.0, np.nan)

    ret_a = df_a["close"].astype(float) / df_a["close"].astype(float).shift(1) - 1.0
    ret_b = df_b["close"].astype(float) / df_b["close"].astype(float).shift(1) - 1.0
    ret_rel = ret_a - ret_b

    out = pd.DataFrame(index=df_a.index)
    out["act_rel_a"] = act_rel_a
    out["act_rel_b"] = act_rel_b
    out["desequilibrio"] = desequilibrio
    out["ret_rel"] = ret_rel
    return out


def indicators(df_a, df_b, act_window, deseq_mult, ret_min, recup_frac, hold_max):
    core = _compute_core(df_a, df_b, act_window)

    desequilibrio = core["desequilibrio"]
    ret_rel = core["ret_rel"]

    cheap_cond = (desequilibrio >= deseq_mult) & (ret_rel <= -ret_min)
    expensive_cond = (desequilibrio <= (1.0 / deseq_mult)) & (ret_rel >= ret_min)

    out = core.copy()
    out["cheap_cond"] = cheap_cond.fillna(False)
    out["expensive_cond"] = expensive_cond.fillna(False)
    return out


def generate_signals(df_a, df_b, act_window, deseq_mult, ret_min, recup_frac, hold_max):
    core = _compute_core(df_a, df_b, act_window)
    ret_rel = core["ret_rel"].fillna(0.0)
    desequilibrio = core["desequilibrio"]

    cheap_cond = ((desequilibrio >= deseq_mult) & (core["ret_rel"] <= -ret_min)).fillna(False)
    expensive_cond = ((desequilibrio <= (1.0 / deseq_mult)) & (core["ret_rel"] >= ret_min)).fillna(False)

    # Nunca ambas a la vez (son mutuamente excluyentes por construcción,
    # pero se fuerza por seguridad).
    both = cheap_cond & expensive_cond
    cheap_cond = cheap_cond & ~both
    expensive_cond = expensive_cond & ~both

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    ret_rel_vals = ret_rel.values
    cheap_vals = cheap_cond.values
    expensive_vals = expensive_cond.values

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1
    dislocation = 0.0  # ret_rel en el momento de la entrada
    cum_since_entry = 0.0

    for i in range(n):
        r = ret_rel_vals[i]

        if state == 1:
            cum_since_entry += r
            bars_held = i - entry_bar
            recovered = cum_since_entry >= recup_frac * abs(dislocation)
            if recovered or bars_held >= hold_max:
                salidas_largo.iloc[i] = True
                state = 0
        elif state == -1:
            cum_since_entry += r
            bars_held = i - entry_bar
            recovered = cum_since_entry <= -recup_frac * abs(dislocation)
            if recovered or bars_held >= hold_max:
                salidas_corto.iloc[i] = True
                state = 0

        if state == 0:
            if cheap_vals[i]:
                entradas_largo.iloc[i] = True
                state = 1
                entry_bar = i
                dislocation = r
                cum_since_entry = 0.0
            elif expensive_vals[i]:
                entradas_corto.iloc[i] = True
                state = -1
                entry_bar = i
                dislocation = r
                cum_since_entry = 0.0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto