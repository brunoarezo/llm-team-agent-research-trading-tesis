import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "anchor_n": (60, 400, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "coherence_n": (3, 30, "int"),
    "hold_max": (5, 80, "int"),
}

# Ventana fija (no es parámetro libre) para normalizar cada pata por su propia
# volatilidad realizada de retornos y poder compararlas en la misma escala.
_VOL_N = 20


def indicators(df_a, df_b, anchor_n, z_entry, z_exit, coherence_n, hold_max):
    la = np.log(df_a["close"])
    lb = np.log(df_b["close"])

    ret_a = la.diff()
    ret_b = lb.diff()

    # Volatilidad realizada rezagada un periodo: escala conocida al cierre de
    # la barra anterior, nunca usa el propio retorno que está normalizando.
    vola = ret_a.rolling(_VOL_N).std().shift(1)
    volb = ret_b.rolling(_VOL_N).std().shift(1)

    ret_a_norm = ret_a / vola
    ret_b_norm = ret_b / volb

    la_norm = ret_a_norm.cumsum()
    lb_norm = ret_b_norm.cumsum()

    s = la_norm - lb_norm

    # Ancla larga: media y desviación rezagadas (conocidas al cierre de la
    # barra anterior) sobre una ventana amplia -> z-score estacionario.
    mu = s.rolling(anchor_n).mean().shift(1)
    sd = s.rolling(anchor_n).std().shift(1)
    z = (s - mu) / sd

    # Filtro de coherencia: ¿hubo una barra "en banda" (|z|<1) en alguna de
    # las coherence_n barras previas? Marca dislocación reciente, no deriva.
    calm = (z.abs() < 1.0).astype(float)
    coherent = calm.rolling(coherence_n, min_periods=1).max().fillna(0.0).astype(bool)

    df = pd.DataFrame(
        {
            "s": s,
            "mu": mu,
            "sd": sd,
            "z": z,
            "coherent": coherent,
        },
        index=df_a.index,
    )
    return df


def generate_signals(df_a, df_b, anchor_n, z_entry, z_exit, coherence_n, hold_max):
    ind = indicators(df_a, df_b, anchor_n, z_entry, z_exit, coherence_n, hold_max)

    z_prev = ind["z"].shift(1)
    coherent_prev = ind["coherent"].shift(1).fillna(False).astype(bool)

    cheap = (z_prev <= -z_entry) & coherent_prev
    expensive = (z_prev >= z_entry) & coherent_prev
    exit_cond = (z_prev.abs() <= z_exit)

    cheap = cheap.fillna(False)
    expensive = expensive.fillna(False)
    exit_cond = exit_cond.fillna(False)

    idx = df_a.index
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(len(idx)):
        if position == 0:
            if cheap.iloc[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive.iloc[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if exit_cond.iloc[i] or bars_in_pos >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if exit_cond.iloc[i] or bars_in_pos >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short