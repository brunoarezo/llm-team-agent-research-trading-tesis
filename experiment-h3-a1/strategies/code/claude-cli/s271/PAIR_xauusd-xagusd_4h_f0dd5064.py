import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "shock_n": (1, 6, "int"),
    "k_shock": (1.0, 4.0, "float"),
    "k_quiet": (0.2, 1.5, "float"),
    "hold_max": (3, 40, "int"),
}


def _norm_shock(df, vol_n, shock_n):
    ret1 = df["close"].pct_change()
    vol = ret1.rolling(vol_n, min_periods=vol_n).std()
    shock_ret = df["close"].pct_change(shock_n)
    r_norm = shock_ret / (vol * math.sqrt(shock_n))
    return r_norm.replace([np.inf, -np.inf], np.nan)


def indicators(df_a, df_b, vol_n, shock_n, k_shock, k_quiet, hold_max):
    idx = df_a.index.intersection(df_b.index)
    r_a = _norm_shock(df_a, vol_n, shock_n).reindex(idx)
    r_b = _norm_shock(df_b, vol_n, shock_n).reindex(idx)

    diff = r_a - r_b

    out = pd.DataFrame(index=idx)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["diff"] = diff
    out["a_shock_down"] = r_a < -k_shock
    out["a_shock_up"] = r_a > k_shock
    out["b_quiet"] = r_b.abs() < k_quiet
    out["b_shock_down"] = r_b < -k_shock
    out["b_shock_up"] = r_b > k_shock
    out["a_quiet"] = r_a.abs() < k_quiet
    return out


def generate_signals(df_a, df_b, vol_n, shock_n, k_shock, k_quiet, hold_max):
    ind = indicators(df_a, df_b, vol_n, shock_n, k_shock, k_quiet, hold_max)
    idx = ind.index

    r_a = ind["r_a"]
    r_b = ind["r_b"]
    diff = ind["diff"]

    valid = r_a.notna() & r_b.notna()

    # Spread barato (largo A / corto B): A cayó fuerte solo, B tranquilo
    cond_long = valid & (r_a < -k_shock) & (r_b.abs() < k_quiet)
    # Spread caro (corto A / largo B): A subió fuerte solo, B tranquilo
    cond_short = valid & (r_a > k_shock) & (r_b.abs() < k_quiet)

    # Excluir el caso simétrico donde B también choca (evita ambigüedad y
    # asegura exclusividad frente al caso en que ambas patas se muevan mucho)
    both_calm_cond_long = cond_long & (~(r_b < -k_shock)) & (~(r_b > k_shock))
    both_calm_cond_short = cond_short & (~(r_b < -k_shock)) & (~(r_b > k_shock))

    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    in_long = False
    in_short = False
    entry_diff = 0.0
    bars_held = 0

    diff_vals = diff.values
    long_cond_vals = both_calm_cond_long.values
    short_cond_vals = both_calm_cond_short.values

    for i in range(len(idx)):
        d = diff_vals[i]
        d_valid = not np.isnan(d)

        # Gestionar salidas primero (posiciones abiertas en barras previas)
        if in_long:
            bars_held += 1
            crossed = d_valid and (
                (entry_diff < 0 and d >= 0) or (np.sign(d) != np.sign(entry_diff) if entry_diff != 0 else d >= 0)
            )
            timed_out = bars_held >= hold_max
            if crossed or timed_out or not d_valid:
                salidas_largo.iloc[i] = True
                in_long = False
                bars_held = 0

        elif in_short:
            bars_held += 1
            crossed = d_valid and (
                (entry_diff > 0 and d <= 0) or (np.sign(d) != np.sign(entry_diff) if entry_diff != 0 else d <= 0)
            )
            timed_out = bars_held >= hold_max
            if crossed or timed_out or not d_valid:
                salidas_corto.iloc[i] = True
                in_short = False
                bars_held = 0

        # Evaluar nuevas entradas solo si no hay posición abierta tras la gestión de salida
        if (not in_long) and (not in_short) and d_valid:
            if long_cond_vals[i]:
                entradas_largo.iloc[i] = True
                in_long = True
                entry_diff = d
                bars_held = 0
            elif short_cond_vals[i]:
                entradas_corto.iloc[i] = True
                in_short = True
                entry_diff = d
                bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto