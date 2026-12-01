import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_disloc": (1.0, 4.0, "float"),
    "ratio": (1.5, 6.0, "float"),
    "hold_bars": (5, 40, "int"),
    "exit_frac": (0.3, 0.8, "float"),
}


def indicators(df_a, df_b, n_vol, k_disloc, ratio, hold_bars, exit_frac):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    r_a = np.log(close_a / close_a.shift(1))
    r_b = np.log(close_b / close_b.shift(1))

    # volatilidad realizada calculada solo con barras PREVIAS (shift(1)),
    # así el propio retorno extremo de la barra actual no se diluye
    # normalizándose contra sí mismo.
    vol_a = r_a.rolling(n_vol).std().shift(1)
    vol_b = r_b.rolling(n_vol).std().shift(1)

    r_a_norm = r_a / vol_a
    r_b_norm = r_b / vol_b

    diff_norm = r_a_norm - r_b_norm

    out = pd.DataFrame(index=idx)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["r_a_norm"] = r_a_norm
    out["r_b_norm"] = r_b_norm
    out["diff_norm"] = diff_norm
    return out


def generate_signals(df_a, df_b, n_vol, k_disloc, ratio, hold_bars, exit_frac):
    ind = indicators(df_a, df_b, n_vol, k_disloc, ratio, hold_bars, exit_frac)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    r_a_norm = ind["r_a_norm"]
    r_b_norm = ind["r_b_norm"]
    diff_norm = ind["diff_norm"]

    umbral_b = k_disloc / ratio

    state = 0  # 0 = plano, 1 = largo spread (largo a / corto b), -1 = corto spread
    entry_diff = 0.0
    cum_diff = 0.0
    bars_in_pos = 0

    for i in range(len(idx)):
        ra = r_a_norm.iloc[i]
        rb = r_b_norm.iloc[i]
        d = diff_norm.iloc[i]

        if np.isnan(ra) or np.isnan(rb) or np.isnan(d):
            continue

        if state == 0:
            # a se mueve extremo en una direccion, b no acompaña proporcionalmente
            cond_largo = (ra <= -k_disloc) and (rb > -umbral_b)
            cond_corto = (ra >= k_disloc) and (rb < umbral_b)

            if cond_largo and not cond_corto:
                entradas_largo.iloc[i] = True
                state = 1
                entry_diff = d
                cum_diff = d
                bars_in_pos = 0
            elif cond_corto and not cond_largo:
                entradas_corto.iloc[i] = True
                state = -1
                entry_diff = d
                cum_diff = d
                bars_in_pos = 0

        elif state == 1:
            bars_in_pos += 1
            cum_diff += d
            recuperado = cum_diff >= entry_diff * (1.0 - exit_frac)
            if recuperado or bars_in_pos >= hold_bars:
                salidas_largo.iloc[i] = True
                state = 0
                entry_diff = 0.0
                cum_diff = 0.0
                bars_in_pos = 0

        elif state == -1:
            bars_in_pos += 1
            cum_diff += d
            recuperado = cum_diff <= entry_diff * (1.0 - exit_frac)
            if recuperado or bars_in_pos >= hold_bars:
                salidas_corto.iloc[i] = True
                state = 0
                entry_diff = 0.0
                cum_diff = 0.0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto