import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_n": (20, 100, "int"),
    "acc_n": (5, 40, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.0, "float"),
    "hold_max": (10, 150, "int"),
}


def _core(df_a, df_b, beta_n, acc_n):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].loc[idx].astype(float)
    close_b = df_b["close"].loc[idx].astype(float)

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    cov_ab = ret_b.rolling(window=beta_n, min_periods=beta_n).cov(ret_a)
    var_a = ret_a.rolling(window=beta_n, min_periods=beta_n).var()
    beta = cov_ab / var_a

    resid = ret_b - beta * ret_a
    cum_resid = resid.rolling(window=acc_n, min_periods=acc_n).sum()
    dispersion = cum_resid.rolling(window=beta_n, min_periods=beta_n).std()
    z_score = cum_resid / dispersion

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["beta"] = beta
    out["resid"] = resid
    out["cum_resid"] = cum_resid
    out["dispersion"] = dispersion
    out["z_score"] = z_score
    return out


def indicators(df_a, df_b, beta_n, acc_n, z_in, z_out, hold_max):
    return _core(df_a, df_b, beta_n, acc_n)


def generate_signals(df_a, df_b, beta_n, acc_n, z_in, z_out, hold_max):
    ind = _core(df_a, df_b, beta_n, acc_n)
    idx = ind.index
    z = ind["z_score"].values
    n = len(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0
    entry_i = -1

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue
        if position == 0:
            if zi > z_in:
                position = 1
                entry_i = i
                entradas_largo[i] = True
            elif zi < -z_in:
                position = -1
                entry_i = i
                entradas_corto[i] = True
        else:
            held = i - entry_i
            if abs(zi) < z_out or held >= hold_max:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                entry_i = -1

    entradas_largo = pd.Series(entradas_largo, index=idx).reindex(df_a.index, fill_value=False)
    salidas_largo = pd.Series(salidas_largo, index=idx).reindex(df_a.index, fill_value=False)
    entradas_corto = pd.Series(entradas_corto, index=idx).reindex(df_a.index, fill_value=False)
    salidas_corto = pd.Series(salidas_corto, index=idx).reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto