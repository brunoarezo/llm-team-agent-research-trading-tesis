import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Reversión del spread AUD-NZD condicionada a dislocación de una sola pata
#
# s = log(close_AUDUSD) - log(close_NZDUSD)
# El evento operable es un salto reciente y anómalo de s (pocas barras,
# normalizado por la volatilidad típica de saltos de ese tamaño) que además
# viene mayoritariamente de una sola divisa y ocurre en sesión líquida.
# Se opera en contra del salto esperando una reversión parcial hacia el
# nivel previo, con objetivo, stop y tiempo máximo definidos en la propia
# magnitud del desplazamiento.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "k": (2, 15, "int"),          # barras del retorno de spread reciente
    "W": (100, 700, "int"),       # ventana para la volatilidad típica del spread
    "g": (1.0, 3.5, "float"),     # umbral de shock (en desviaciones típicas)
    "f": (0.2, 0.8, "float"),     # fracción del desplazamiento a recuperar para salir
    "stop_mult": (1.0, 3.0, "float"),  # múltiplo del desplazamiento original para el stop
}

# Constantes fijas de diseño (no son parámetros libres del contrato):
MAX_BARS = 24              # cierre forzado tras ~1 día
DISLOCATION_FRAC = 0.6     # exigencia de que una sola pata explique el movimiento
SESSION_START_HOUR = 1     # 01:00 (hora del índice, asumida CET)
SESSION_END_HOUR = 20      # 20:00 (hora del índice, asumida CET)


def indicators(df_a, df_b, k, W, g, f, stop_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    s = log_a - log_b
    s_pre = s.shift(k)                       # nivel del spread k barras atrás (causal)
    spread_ret_k = s - s_pre                  # desplazamiento reciente del spread

    sigma_d = spread_ret_k.rolling(window=W, min_periods=W).std()
    shock = spread_ret_k / sigma_d.replace(0.0, np.nan)

    ret_a_k = log_a - log_a.shift(k)
    ret_b_k = log_b - log_b.shift(k)
    abs_a = ret_a_k.abs()
    abs_b = ret_b_k.abs()
    denom = (abs_a + abs_b).replace(0.0, np.nan)
    dom_frac = np.maximum(abs_a, abs_b) / denom  # fracción del movimiento debida a una pata

    hour = pd.Series(s.index.hour, index=s.index)
    session_ok = (hour >= SESSION_START_HOUR) & (hour <= SESSION_END_HOUR)

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["spread_pre"] = s_pre
    out["spread_return_k"] = spread_ret_k
    out["sigma_spread_return"] = sigma_d
    out["shock"] = shock
    out["ret_a_k"] = ret_a_k
    out["ret_b_k"] = ret_b_k
    out["dom_frac"] = dom_frac
    out["session_ok"] = session_ok
    return out


def generate_signals(df_a, df_b, k, W, g, f, stop_mult):
    ind = indicators(df_a, df_b, k, W, g, f, stop_mult)
    idx = ind.index
    n = len(idx)

    spread = ind["spread"].to_numpy()
    spread_pre = ind["spread_pre"].to_numpy()
    shock = ind["shock"].to_numpy()
    dom_frac = ind["dom_frac"].to_numpy()
    session_ok = ind["session_ok"].to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    target = np.nan
    stop = np.nan
    bars_held = 0

    for i in range(n):
        sh = shock[i]
        sp = spread[i]
        pre = spread_pre[i]
        dom = dom_frac[i]
        sess = session_ok[i]

        if position == 0:
            valid = (
                not math.isnan(sh)
                and not math.isnan(pre)
                and not math.isnan(dom)
                and not math.isnan(sp)
                and bool(sess)
            )
            if valid and dom > DISLOCATION_FRAC:
                if sh < -g:
                    # spread barato: desplazamiento negativo -> largo spread
                    displacement = sp - pre
                    target = sp + f * (pre - sp)
                    stop = sp - stop_mult * abs(displacement)
                    position = 1
                    bars_held = 0
                    entries_long[i] = True
                elif sh > g:
                    # spread caro: desplazamiento positivo -> corto spread
                    displacement = sp - pre
                    target = sp + f * (pre - sp)
                    stop = sp + stop_mult * abs(displacement)
                    position = -1
                    bars_held = 0
                    entries_short[i] = True

        elif position == 1:
            bars_held += 1
            if not math.isnan(sp):
                if sp >= target or sp <= stop or bars_held >= MAX_BARS:
                    exits_long[i] = True
                    position = 0

        elif position == -1:
            bars_held += 1
            if not math.isnan(sp):
                if sp <= target or sp >= stop or bars_held >= MAX_BARS:
                    exits_short[i] = True
                    position = 0

    entries_long_s = pd.Series(entries_long, index=idx)
    exits_long_s = pd.Series(exits_long, index=idx)
    entries_short_s = pd.Series(entries_short, index=idx)
    exits_short_s = pd.Series(exits_short, index=idx)

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s