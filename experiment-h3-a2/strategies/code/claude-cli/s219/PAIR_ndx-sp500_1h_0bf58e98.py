import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ret": (5, 60, "int"),        # barras para el retorno relativo ndx - sp500
    "n_act": (10, 100, "int"),      # ventana para mediana/desv. de actividad y de r
    "k_ret": (1.0, 3.0, "float"),   # umbral de r en desviaciones típicas
    "frac_act": (0.3, 0.9, "float"),# techo de actividad relativa normalizada
    "hold_max": (5, 120, "int"),    # barras máximas en posición
}


def indicators(df_a, df_b, n_ret, n_act, k_ret, frac_act, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    # Retorno relativo ndx (A) menos sp500 (B) sobre n_ret barras cerradas.
    ret_a = close_a.pct_change(n_ret)
    ret_b = close_b.pct_change(n_ret)
    r = ret_a - ret_b

    # Estandarización causal de r usando solo información pasada/actual.
    r_mean = r.rolling(n_act, min_periods=n_act).mean()
    r_std = r.rolling(n_act, min_periods=n_act).std()
    z_r = (r - r_mean) / r_std

    # Ratio de actividad (tics/volumen) ndx sobre sp500, normalizada por su
    # propia mediana móvil de n_act barras.
    act_ratio = vol_a / vol_b.replace(0, np.nan)
    act_ratio_med = act_ratio.rolling(n_act, min_periods=n_act).median()
    a_norm = act_ratio / act_ratio_med.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["r"] = r
    out["r_mean"] = r_mean
    out["r_std"] = r_std
    out["z_r"] = z_r
    out["act_ratio"] = act_ratio
    out["act_ratio_med"] = act_ratio_med
    out["a_norm"] = a_norm
    return out


def generate_signals(df_a, df_b, n_ret, n_act, k_ret, frac_act, hold_max):
    ind = indicators(df_a, df_b, n_ret, n_act, k_ret, frac_act, hold_max)

    r = ind["r"].to_numpy()
    z_r = ind["z_r"].to_numpy()
    a_norm = ind["a_norm"].to_numpy()

    raw_long = np.where(np.isnan(z_r) | np.isnan(a_norm), False,
                         (z_r < -k_ret) & (a_norm < frac_act))
    raw_short = np.where(np.isnan(z_r) | np.isnan(a_norm), False,
                          (z_r > k_ret) & (a_norm < frac_act))

    n = len(df_a.index)
    idx = df_a.index

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_i = -1

    for i in range(n):
        ri = r[i]
        if state == 0:
            if raw_long[i]:
                state = 1
                entry_i = i
                entradas_largo[i] = True
            elif raw_short[i]:
                state = -1
                entry_i = i
                entradas_corto[i] = True
        else:
            bars_held = i - entry_i
            if np.isnan(ri):
                cruzo_cero = False
            elif state == 1:
                cruzo_cero = ri >= 0.0
            else:
                cruzo_cero = ri <= 0.0

            if cruzo_cero or bars_held >= hold_max:
                if state == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                state = 0
                entry_i = -1

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto