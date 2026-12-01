import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia: reversión del spread sintético s = log(usdchf) + log(eurusd)
# (equivalente algebraico a log(eurchf), residuo anclado por la política del
# SNB). "Largo el spread" = comprar df_a (usdchf) y vender df_b (eurusd).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "lookback": (20, 200, "int"),        # ventana de media/desviación del spread
    "lookback_fast": (3, 20, "int"),     # ventana del retorno "de una sola pata"
    "z_entry": (1.0, 3.0, "float"),      # umbral de entrada en z-score
    "z_exit": (0.1, 1.5, "float"),       # umbral de salida en z-score (hacia cero)
    "ratio_pata": (1.2, 3.0, "float"),   # cuánto debe dominar una pata sobre la otra
}


def _synthetic_spread(df_a, df_b):
    # copy() evita mutar los DataFrames del llamador y evita cualquier
    # problema de arrays de solo lectura al construir nuevas Series.
    log_a = np.log(df_a["close"].astype(float)).copy()
    log_b = np.log(df_b["close"].astype(float)).copy()
    s = log_a + log_b
    return log_a, log_b, s


def indicators(df_a, df_b, lookback, lookback_fast, z_entry, z_exit, ratio_pata):
    log_a, log_b, s = _synthetic_spread(df_a, df_b)

    mean = s.rolling(window=lookback, min_periods=lookback).mean()
    std = s.rolling(window=lookback, min_periods=lookback).std()
    zscore = (s - mean) / std.replace(0.0, np.nan)

    # retorno "de una sola pata" sobre lookback_fast barras, en log-espacio,
    # usando solo información pasada (diff hacia atrás, sin shift negativo).
    ret_a = log_a.diff(lookback_fast)
    ret_b = log_b.diff(lookback_fast)

    abs_ret_a = ret_a.abs()
    abs_ret_b = ret_b.abs()

    # umbral de salida efectivo, siempre por debajo del de entrada, sin
    # añadir un parámetro nuevo (evita solapes entre entrada y salida).
    z_exit_eff = min(z_exit, 0.9 * z_entry)

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore
    out["ret_a_fast"] = ret_a
    out["ret_b_fast"] = ret_b
    out["abs_ret_a_fast"] = abs_ret_a
    out["abs_ret_b_fast"] = abs_ret_b
    out["leg_dominance_a"] = abs_ret_a - ratio_pata * abs_ret_b
    out["leg_dominance_b"] = abs_ret_b - ratio_pata * abs_ret_a
    out["z_exit_eff"] = z_exit_eff
    return out


def generate_signals(df_a, df_b, lookback, lookback_fast, z_entry, z_exit, ratio_pata):
    ind = indicators(df_a, df_b, lookback, lookback_fast, z_entry, z_exit, ratio_pata)

    z = ind["zscore"]
    z_prev = z.shift(1)
    z_exit_eff = ind["z_exit_eff"].iloc[0] if len(ind) > 0 else min(z_exit, 0.9 * z_entry)

    leg_dom_a = ind["leg_dominance_a"] > 0.0   # usdchf se movió solo (dominante)
    leg_dom_b = ind["leg_dominance_b"] > 0.0   # eurusd se movió solo (dominante)

    valid = z.notna() & z_prev.notna()

    # Spread barato -> largo del spread (comprar usdchf, vender eurusd)
    entradas_largo = valid & (z <= -z_entry) & leg_dom_a

    # Spread caro -> corto del spread (vender usdchf, comprar eurusd)
    entradas_corto = valid & (z >= z_entry) & leg_dom_b

    # Salidas por cruce del z-score hacia cero, evitando solape con la entrada
    # porque z_exit_eff < z_entry por construcción.
    salidas_largo = valid & (z_prev < -z_exit_eff) & (z >= -z_exit_eff)
    salidas_corto = valid & (z_prev > z_exit_eff) & (z <= z_exit_eff)

    # Asegurar exclusividad mutua total entre las cuatro series booleanas.
    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    salidas_largo = salidas_largo & ~entradas_largo & ~entradas_corto
    salidas_corto = salidas_corto & ~entradas_largo & ~entradas_corto & ~salidas_largo

    entradas_largo = entradas_largo.fillna(False).astype(bool)
    salidas_largo = salidas_largo.fillna(False).astype(bool)
    entradas_corto = entradas_corto.fillna(False).astype(bool)
    salidas_corto = salidas_corto.fillna(False).astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto