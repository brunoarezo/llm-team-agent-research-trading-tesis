import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "k_in": (1.0, 3.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "rev_frac": (0.2, 0.9, "float"),
    "hold_max": (4, 60, "int"),
}


def _compute_core(df_a, df_b, lookback, vol_mult):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    d = ret_a - ret_b
    desv = d.rolling(lookback, min_periods=lookback).std()
    z = d / desv

    vol_a_ma = df_a["volume"].rolling(lookback, min_periods=lookback).mean()
    vol_b_ma = df_b["volume"].rolling(lookback, min_periods=lookback).mean()

    ratio_a = df_a["volume"] / vol_a_ma
    ratio_b = df_b["volume"] / vol_b_ma

    activity_ok = (ratio_a > vol_mult) | (ratio_b > vol_mult)

    return ret_a, ret_b, d, desv, z, ratio_a, ratio_b, activity_ok


def indicators(df_a, df_b, lookback, k_in, vol_mult, rev_frac, hold_max):
    ret_a, ret_b, d, desv, z, ratio_a, ratio_b, activity_ok = _compute_core(
        df_a, df_b, lookback, vol_mult
    )

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["desv"] = desv
    out["z"] = z
    out["ratio_vol_a"] = ratio_a
    out["ratio_vol_b"] = ratio_b
    out["activity_ok"] = activity_ok.astype(float)
    out["cheap_raw"] = ((z < -k_in) & activity_ok).astype(float)
    out["expensive_raw"] = ((z > k_in) & activity_ok).astype(float)
    return out


def generate_signals(df_a, df_b, lookback, k_in, vol_mult, rev_frac, hold_max):
    ret_a, ret_b, d, desv, z, ratio_a, ratio_b, activity_ok = _compute_core(
        df_a, df_b, lookback, vol_mult
    )

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & activity_ok

    cheap = valid & (z < -k_in)
    expensive = valid & (z > k_in)

    z_vals = z.to_numpy()
    cheap_vals = cheap.to_numpy()
    expensive_vals = expensive.to_numpy()

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    # Estado: 0 = plano, 1 = largo el spread, -1 = corto el spread
    state = 0
    entry_bar = -1
    entry_d_cum = 0.0  # dislocacion inicial (en unidades de d acumulado desde la entrada)
    cum_d_since_entry = 0.0

    d_vals = d.to_numpy()

    for i in range(n):
        if state == 0:
            if cheap_vals[i]:
                state = 1
                entry_bar = i
                entry_d_cum = z_vals[i]  # dislocacion inicial de referencia (signo negativo)
                cum_d_since_entry = 0.0
                ent_l[i] = True
            elif expensive_vals[i]:
                state = -1
                entry_bar = i
                entry_d_cum = z_vals[i]  # dislocacion inicial de referencia (signo positivo)
                cum_d_since_entry = 0.0
                ent_c[i] = True
        else:
            # acumular el retorno del spread desde la barra siguiente a la entrada
            if i > entry_bar and not np.isnan(d_vals[i]):
                cum_d_since_entry += d_vals[i]

            bars_held = i - entry_bar
            exit_now = False

            if state == 1:
                # entramos porque d estaba muy negativo (spread barato);
                # revertir significa que cum_d_since_entry se ha vuelto positivo
                # compensando una fraccion rev_frac de la dislocacion inicial.
                target = rev_frac * abs(entry_d_cum) * desv.iloc[i] if not np.isnan(desv.iloc[i]) else np.nan
                if not np.isnan(target) and cum_d_since_entry >= target:
                    exit_now = True
            else:
                target = rev_frac * abs(entry_d_cum) * desv.iloc[i] if not np.isnan(desv.iloc[i]) else np.nan
                if not np.isnan(target) and cum_d_since_entry <= -target:
                    exit_now = True

            if bars_held >= hold_max:
                exit_now = True

            if exit_now:
                if state == 1:
                    sal_l[i] = True
                else:
                    sal_c[i] = True
                state = 0
                entry_bar = -1
                entry_d_cum = 0.0
                cum_d_since_entry = 0.0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto