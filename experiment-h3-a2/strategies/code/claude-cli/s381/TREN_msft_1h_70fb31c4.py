import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_tendencia": (10, 100, "int"),      # longitud de la SMA horaria que define la tendencia primaria
    "q_cierre": (0.1, 0.5, "float"),      # umbral de cuartil inferior del rango de la sesión previa
    "ret_umbral": (-0.02, 0.0, "float"),  # retorno máximo (negativo) exigido a la sesión previa
    "hold_bars": (3, 40, "int"),          # barras horarias máximas en la posición
}


def _session_frame(df, n_tendencia):
    eps = 1e-9
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sma_trend = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    # etiqueta de sesión regular (un día de calendario de barras horarias)
    session = pd.Series(df.index.normalize(), index=df.index)

    sess_high = high.groupby(session).max()
    sess_low = low.groupby(session).min()
    sess_close = close.groupby(session).last()
    sess_open = open_.groupby(session).first()
    sess_return = sess_close / sess_open - 1.0
    sess_quartile = (sess_close - sess_low) / (sess_high - sess_low + eps)
    sess_sma_end = sma_trend.groupby(session).last()

    sess_df = pd.DataFrame(
        {
            "high": sess_high,
            "close": sess_close,
            "return": sess_return,
            "quartile": sess_quartile,
            "sma_end": sess_sma_end,
        }
    )
    # desplazamiento a NIVEL DE SESION (positivo): estadisticos de la sesion
    # ya cerrada, nunca de la sesion en curso.
    sess_prev = sess_df.shift(1)

    prev_quartile = session.map(sess_prev["quartile"])
    prev_return = session.map(sess_prev["return"])
    prev_close = session.map(sess_prev["close"])
    prev_sma_end = session.map(sess_prev["sma_end"])
    prev_high = session.map(sess_prev["high"])

    is_first_bar = (session != session.shift(1)).astype(bool)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "prev_quartile": prev_quartile,
            "prev_return": prev_return,
            "prev_close": prev_close,
            "prev_sma_end": prev_sma_end,
            "prev_high": prev_high,
            "is_first_bar": is_first_bar.astype(float),
        },
        index=df.index,
    )
    return out


def indicators(df, n_tendencia, q_cierre, ret_umbral, hold_bars):
    feat = _session_frame(df, n_tendencia)
    feat["q_cierre"] = q_cierre
    feat["ret_umbral"] = ret_umbral
    feat["hold_bars"] = float(hold_bars)
    return feat


def generate_signals(df, n_tendencia, q_cierre, ret_umbral, hold_bars):
    feat = _session_frame(df, n_tendencia)

    is_first_bar = feat["is_first_bar"].astype(bool)
    cond_quartil = feat["prev_quartile"] < q_cierre
    cond_tendencia = feat["prev_close"] > feat["prev_sma_end"]
    cond_retorno = feat["prev_return"] < ret_umbral

    entries = (is_first_bar & cond_quartil & cond_tendencia & cond_retorno).fillna(False)
    entries = entries.astype(bool)

    close = df["close"].values
    sma_trend = feat["sma_trend"].values
    prev_high = feat["prev_high"].values

    n = len(df)
    idx = np.arange(n)
    entry_positions = np.where(entries.values, idx, -1)
    last_entry_pos = np.maximum.accumulate(entry_positions)
    has_entry = last_entry_pos >= 0

    bars_since = idx - last_entry_pos
    exit_hold = has_entry & (bars_since >= hold_bars)

    entry_ref_high = np.full(n, np.nan)
    entry_ref_high[has_entry] = prev_high[last_entry_pos[has_entry]]
    exit_breakout = has_entry & (close > entry_ref_high)

    with np.errstate(invalid="ignore"):
        exit_trend_invalid = has_entry & (close < sma_trend)

    exits_arr = exit_hold | exit_breakout | exit_trend_invalid
    exits_arr = np.nan_to_num(exits_arr.astype(float), nan=0.0).astype(bool)

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits