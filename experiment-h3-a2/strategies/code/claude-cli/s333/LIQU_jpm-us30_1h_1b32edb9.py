import numpy as np
import pandas as pd

PARAM_SPACE = {
    "rel_len": (10, 60, "int"),        # dias previos (barras de cierre) para la desv. tipica del spread relativo
    "z_rel": (1.0, 3.0, "float"),      # umbral en desviaciones tipicas para considerar el spread barato/caro
    "session_bars": (5, 10, "int"),    # numero de barras de 1h que componen la sesion regular
    "exit_bar": (1, 5, "int"),         # barra de la sesion siguiente (1 = primera barra) en la que se cierra
}


def _compute(df_a, df_b, rel_len, session_bars, exit_bar):
    idx = df_a.index
    date = pd.Series(idx.date, index=idx)

    # Posicion de cada barra dentro de su dia de sesion, contada SOLO con barras ya vistas (causal).
    bar_idx_in_day = date.groupby(date).cumcount()
    bar_idx_in_day.index = idx

    is_first_bar = bar_idx_in_day == 0
    is_last_bar = bar_idx_in_day == (session_bars - 1)

    # Open de la primera barra del dia, propagado hacia adelante (solo usa el pasado: ffill, nunca bfill).
    first_open_a = df_a["open"].where(is_first_bar).ffill()
    first_open_b = df_b["open"].where(is_first_bar).ffill()

    log_a = np.log(df_a["close"] / first_open_a)
    log_b = np.log(df_b["close"] / first_open_b)
    rel = log_a - log_b

    # Serie de valores de "rel" solo en las barras de cierre de sesion (una observacion por dia),
    # en orden cronologico -> es causal por construccion (no incluye barras futuras dentro del dia).
    rel_daily = rel.where(is_last_bar).dropna()

    # Desviacion tipica sobre los rel_len dias PREVIOS: shift(1) excluye el dia actual (shift positivo = pasado).
    rel_std_daily = rel_daily.rolling(rel_len, min_periods=rel_len).std().shift(1)

    # Se reubica en el indice completo; solo hay valores no nulos en las barras de cierre de sesion.
    rel_std = rel_std_daily.reindex(idx)

    z = rel / rel_std

    out = pd.DataFrame(index=idx)
    out["bar_idx_in_day"] = bar_idx_in_day
    out["is_first_bar"] = is_first_bar
    out["is_last_bar"] = is_last_bar
    out["rel"] = rel
    out["rel_std"] = rel_std
    out["z"] = z
    out["exit_mask"] = (bar_idx_in_day == (exit_bar - 1)) & (bar_idx_in_day != (session_bars - 1))
    return out


def indicators(df_a, df_b, rel_len, z_rel, session_bars, exit_bar):
    comp = _compute(df_a, df_b, rel_len, session_bars, exit_bar)
    comp["umbral_superior"] = z_rel * comp["rel_std"]
    comp["umbral_inferior"] = -z_rel * comp["rel_std"]
    return comp


def generate_signals(df_a, df_b, rel_len, z_rel, session_bars, exit_bar):
    comp = _compute(df_a, df_b, rel_len, session_bars, exit_bar)

    valido = comp["is_last_bar"] & comp["rel_std"].notna()

    entradas_largo = (valido & (comp["rel"] < -z_rel * comp["rel_std"])).fillna(False)
    entradas_corto = (valido & (comp["rel"] > z_rel * comp["rel_std"])).fillna(False)

    salidas_largo = comp["exit_mask"].fillna(False)
    salidas_corto = comp["exit_mask"].fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto