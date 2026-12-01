import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_days": (5, 60, "int"),
    "k": (0.5, 3.0, "float"),
    "stop_k": (1.5, 5.0, "float"),
}


def _compute(df_a, df_b, lookback_days, k, stop_k):
    """
    Construye el spread de rendimientos acumulados desde el ancla de la sesión
    anterior (cierre europeo, 17:00 hora servidor) y el umbral de desviación
    típica calculado únicamente con sesiones COMPLETAS y PASADAS.

    Definición de sesión: todo lo que ocurre entre las 17:00 de un día y las
    17:00 del día siguiente pertenece a la misma sesión. Restar 17h a cada
    timestamp y quedarse con la fecha agrupa exactamente eso, sin usar ningún
    dato futuro (es una transformación determinista del propio timestamp de
    la barra, no una consulta a barras posteriores).
    """
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    session_id = pd.Series((idx - pd.Timedelta(hours=17)).floor("D"), index=idx)

    # Último cierre de cada sesión. Se usa EXCLUSIVAMENTE como ancla de la
    # sesión SIGUIENTE (shift(1) a nivel de sesión, nunca de la propia sesión
    # en curso), por lo que al usarse esa sesión ya quedó completamente en el
    # pasado. No se usa shift(-n) en ningún punto.
    last_a_session = close_a.groupby(session_id).last()
    last_b_session = close_b.groupby(session_id).last()
    anchor_a_session = last_a_session.shift(1)
    anchor_b_session = last_b_session.shift(1)

    anchor_a = session_id.map(anchor_a_session)
    anchor_b = session_id.map(anchor_b_session)

    ret_a = np.log(close_a) - np.log(anchor_a)
    ret_b = np.log(close_b) - np.log(anchor_b)
    spread = ret_a - ret_b

    # Estadísticos por sesión (suma, suma de cuadrados, conteo) para poder
    # reconstruir la desviación típica agrupada (pooled) de los spreads
    # observados en las últimas lookback_days sesiones COMPLETAS anteriores,
    # excluyendo siempre el día en curso mediante shift(1) a nivel de sesión
    # antes del rolling.
    sum_x = spread.groupby(session_id).sum()
    sum_x2 = (spread ** 2).groupby(session_id).sum()
    cnt = spread.groupby(session_id).count()

    sum_x_prev = sum_x.shift(1).rolling(lookback_days, min_periods=lookback_days).sum()
    sum_x2_prev = sum_x2.shift(1).rolling(lookback_days, min_periods=lookback_days).sum()
    cnt_prev = cnt.shift(1).rolling(lookback_days, min_periods=lookback_days).sum()

    pooled_mean = sum_x_prev / cnt_prev
    pooled_var = (sum_x2_prev / cnt_prev) - pooled_mean ** 2
    pooled_var = pooled_var.clip(lower=0.0)
    pooled_std = np.sqrt(pooled_var)

    spread_std = session_id.map(pooled_std)

    # Primera barra de cada sesión, detectada comparando con la barra ANTERIOR
    # (shift(1), pasado), nunca con la siguiente. Se usa para forzar el
    # reinicio diario: al comenzar una nueva sesión cualquier posición debe
    # quedar cerrada.
    session_start = session_id.ne(session_id.shift(1)).fillna(True)

    # Cruce de cero, comparado también contra la barra anterior (pasado) y
    # solo dentro de la misma sesión.
    same_session_prev = session_id.eq(session_id.shift(1))
    cross_zero = (
        (np.sign(spread) != np.sign(spread.shift(1)))
        & same_session_prev
        & spread.notna()
        & spread.shift(1).notna()
    )

    valid = spread.notna() & spread_std.notna() & (spread_std > 0)

    entry_threshold = k * spread_std
    stop_threshold = stop_k * spread_std
    zscore = spread / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["entry_threshold"] = entry_threshold
    out["stop_threshold"] = stop_threshold
    out["session_start"] = session_start.astype(bool)
    out["cross_zero"] = cross_zero.fillna(False).astype(bool)
    out["valid"] = valid.fillna(False).astype(bool)
    return out


def indicators(df_a, df_b, lookback_days, k, stop_k):
    return _compute(df_a, df_b, lookback_days, k, stop_k)


def generate_signals(df_a, df_b, lookback_days, k, stop_k):
    out = _compute(df_a, df_b, lookback_days, k, stop_k)

    spread = out["spread"]
    valid = out["valid"]
    entry_th = out["entry_threshold"]
    stop_th = out["stop_threshold"]
    force_exit = out["session_start"]
    cross_zero = out["cross_zero"]

    stop_breach = valid & (spread.abs() > stop_th)
    exit_signal = (force_exit | cross_zero | stop_breach).fillna(False)

    # El corredor de entrada exige estar más allá del umbral de entrada pero
    # todavía dentro del de stop, y que la barra no sea a la vez una barra de
    # cruce de cero o de reinicio de sesión: así una entrada y una salida
    # nunca coinciden en la misma barra.
    entradas_largo = (
        valid
        & (spread < -entry_th)
        & (spread >= -stop_th)
        & (~force_exit)
        & (~cross_zero)
    ).fillna(False)

    entradas_corto = (
        valid
        & (spread > entry_th)
        & (spread <= stop_th)
        & (~force_exit)
        & (~cross_zero)
    ).fillna(False)

    salidas_largo = exit_signal
    salidas_corto = exit_signal

    return (
        entradas_largo.astype(bool),
        salidas_largo.astype(bool),
        entradas_corto.astype(bool),
        salidas_corto.astype(bool),
    )