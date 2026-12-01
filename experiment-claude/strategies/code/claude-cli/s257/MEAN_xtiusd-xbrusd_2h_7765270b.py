import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),        # ventana para la volatilidad (sigma) de r_wti
    "k_sigma": (0.5, 3.0, "float"),  # caida/subida minima de r_wti, en multiplos de sigma
    "ratio_idio": (0.1, 0.9, "float"),  # fraccion maxima en que el brent puede acompanar al wti
    "acum_n": (2, 12, "int"),        # barras para confirmar que la caida/subida es sostenida
    "hold_max": (5, 40, "int"),      # barras maximas en posicion antes de forzar salida
}


def _align_closes(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].loc[idx]
    close_b = df_b["close"].loc[idx]
    return idx, close_a, close_b


def indicators(df_a, df_b, vol_n, k_sigma, ratio_idio, acum_n, hold_max):
    idx, close_a, close_b = _align_closes(df_a, df_b)

    r_wti = np.log(close_a / close_a.shift(1))
    r_brent = np.log(close_b / close_b.shift(1))

    sigma = r_wti.rolling(window=vol_n, min_periods=vol_n).std()
    cum_wti = r_wti.rolling(window=acum_n, min_periods=acum_n).sum()

    # gap_down > 0  <=>  r_brent > ratio_idio * r_wti  (caida idiosincratica del wti)
    gap_down = r_brent - ratio_idio * r_wti
    # gap_up   > 0  <=>  r_brent < ratio_idio * r_wti  (subida idiosincratica del wti)
    gap_up = ratio_idio * r_wti - r_brent

    diff_ret = r_wti - r_brent  # diferencial de retorno wti - brent, barra a barra

    out = pd.DataFrame(
        {
            "r_wti": r_wti,
            "r_brent": r_brent,
            "sigma": sigma,
            "cum_wti": cum_wti,
            "gap_down": gap_down,
            "gap_up": gap_up,
            "diff_ret": diff_ret,
        },
        index=idx,
    )
    return out.reindex(df_a.index)


def generate_signals(df_a, df_b, vol_n, k_sigma, ratio_idio, acum_n, hold_max):
    ind = indicators(df_a, df_b, vol_n, k_sigma, ratio_idio, acum_n, hold_max)

    r_wti = ind["r_wti"]
    sigma = ind["sigma"]
    cum_wti = ind["cum_wti"]
    gap_down = ind["gap_down"]
    gap_up = ind["gap_up"]
    diff_ret = ind["diff_ret"]

    umbral = k_sigma * sigma

    # Entrada larga de spread: wti se hunde de forma idiosincratica y sostenida.
    raw_long = (r_wti < -umbral) & (gap_down > 0) & (cum_wti < 0)
    # Entrada corta de spread: wti sube de forma idiosincratica y sostenida.
    raw_short = (r_wti > umbral) & (gap_up > 0) & (cum_wti > 0)

    raw_long = raw_long.fillna(False)
    raw_short = raw_short.fillna(False)

    idx = ind.index
    n = len(idx)

    raw_long_v = raw_long.to_numpy()
    raw_short_v = raw_short.to_numpy()
    diff_v = diff_ret.to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    cum_since_entry = 0.0

    for i in range(n):
        exited_this_bar = False
        step = diff_v[i]
        if np.isnan(step):
            step = 0.0

        if position == 1:
            bars_in_pos += 1
            cum_since_entry += step
            if cum_since_entry >= 0.0 or bars_in_pos >= hold_max:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
                cum_since_entry = 0.0
                exited_this_bar = True
        elif position == -1:
            bars_in_pos += 1
            cum_since_entry += step
            if cum_since_entry <= 0.0 or bars_in_pos >= hold_max:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0
                cum_since_entry = 0.0
                exited_this_bar = True

        if position == 0 and not exited_this_bar:
            if raw_long_v[i]:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
                cum_since_entry = 0.0
            elif raw_short_v[i]:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
                cum_since_entry = 0.0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto