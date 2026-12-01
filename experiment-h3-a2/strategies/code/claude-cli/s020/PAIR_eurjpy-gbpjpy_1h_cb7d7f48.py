import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (100, 800, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_bars": (12, 300, "int"),
}


def indicators(df_a, df_b, ventana, k, hold_bars):
    # df_a = eurjpy, df_b = gbpjpy
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    banda_superior = media + k * desviacion
    banda_inferior = media - k * desviacion

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "banda_superior": banda_superior,
            "banda_inferior": banda_inferior,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, k, hold_bars):
    ind = indicators(df_a, df_b, ventana, k, hold_bars)

    idx = ind.index
    n = len(idx)

    # Arrays nuevos y escribibles (evita "assignment destination is read-only",
    # que ocurre al mutar arrays derivados de bloques internos de pandas).
    spread_vals = np.asarray(ind["spread"].to_numpy(), dtype=float).copy()
    media_vals = np.asarray(ind["media"].to_numpy(), dtype=float).copy()
    banda_sup_vals = np.asarray(ind["banda_superior"].to_numpy(), dtype=float).copy()
    banda_inf_vals = np.asarray(ind["banda_inferior"].to_numpy(), dtype=float).copy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    entry_bar = -1

    for t in range(1, n):
        s_t = spread_vals[t]
        s_prev = spread_vals[t - 1]
        m_t = media_vals[t]
        bs_t = banda_sup_vals[t]
        bi_t = banda_inf_vals[t]

        if (
            np.isnan(s_t)
            or np.isnan(s_prev)
            or np.isnan(m_t)
            or np.isnan(bs_t)
            or np.isnan(bi_t)
        ):
            continue

        if position == 0:
            barato = (s_t < bi_t) and (s_t > s_prev)
            caro = (s_t > bs_t) and (s_t < s_prev)

            if barato and not caro:
                entradas_largo[t] = True
                position = 1
                entry_bar = t
            elif caro and not barato:
                entradas_corto[t] = True
                position = -1
                entry_bar = t

        elif position == 1:
            cruce_media = s_t >= m_t
            tiempo_agotado = (t - entry_bar) >= hold_bars
            if cruce_media or tiempo_agotado:
                salidas_largo[t] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            cruce_media = s_t <= m_t
            tiempo_agotado = (t - entry_bar) >= hold_bars
            if cruce_media or tiempo_agotado:
                salidas_corto[t] = True
                position = 0
                entry_bar = -1

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto