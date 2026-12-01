import pandas as pd
import numpy as np

# Barras por sesion regular de 1h para una accion de EE. UU. (9:30-16:00 => 7 barras).
# Es una propiedad fija del calendario/timeframe, no un parametro libre ni un dato futuro:
# se conoce de antemano igual que el indice de fechas del propio df.
BARS_PER_SESSION = 7

PARAM_SPACE = {
    "range_len": (5, 30, "int"),      # nro de sesiones previas para el rango medio
    "range_mult": (1.0, 3.0, "float"),  # umbral de rango "no estresado"
    "trend_len": (5, 30, "int"),      # nro de sesiones previas para la SMA de tendencia
    "hold_max": (3, 20, "int"),       # barras maximas de salida forzada
}


def _session_building_blocks(df):
    dates = df.index.normalize()
    pos_in_session = df.groupby(dates).cumcount()
    is_last_bar = pos_in_session == (BARS_PER_SESSION - 1)

    # Maximo/minimo de sesion calculados solo con barras ya cerradas de esa sesion
    # (expanding dentro del grupo de fecha, nunca mira hacia adelante).
    sess_high = df.groupby(dates)["high"].cummax()
    sess_low = df.groupby(dates)["low"].cummin()
    sess_range = sess_high - sess_low

    return dates, pos_in_session, is_last_bar, sess_range


def indicators(df, range_len, range_mult, trend_len, hold_max):
    close = df["close"]
    dates, pos_in_session, is_last_bar, sess_range = _session_building_blocks(df)

    session_end_idx = df.index[is_last_bar]
    sess_range_end = sess_range.loc[session_end_idx]
    close_end = close.loc[session_end_idx]

    # Media del rango de sesion sobre las ultimas range_len sesiones YA CERRADAS:
    # rolling sobre la serie de sesiones (una fila por sesion, en orden cronologico)
    # y shift(1) para excluir la sesion actual del promedio.
    avg_range_prior = (
        sess_range_end.rolling(range_len, min_periods=range_len).mean().shift(1)
    )

    # SMA de cierres de sesion sobre sesiones anteriores ya materializadas.
    sma_trend_prior = (
        close_end.rolling(trend_len, min_periods=trend_len).mean().shift(1)
    )

    range_ratio_full = pd.Series(np.nan, index=df.index)
    range_ratio_full.loc[session_end_idx] = (sess_range_end / avg_range_prior).to_numpy()

    sma_trend_full = pd.Series(np.nan, index=df.index)
    sma_trend_full.loc[session_end_idx] = sma_trend_prior.to_numpy()

    sess_close_full = pd.Series(np.nan, index=df.index)
    sess_close_full.loc[session_end_idx] = close_end.to_numpy()

    sess_range_full = pd.Series(np.nan, index=df.index)
    sess_range_full.loc[session_end_idx] = sess_range_end.to_numpy()

    out = pd.DataFrame(
        {
            "pos_in_session": pos_in_session.astype(float),
            "is_last_bar": is_last_bar.astype(float),
            "sess_range": sess_range_full,
            "range_ratio": range_ratio_full,
            "sess_close": sess_close_full,
            "sma_trend": sma_trend_full,
        },
        index=df.index,
    )
    return out


def generate_signals(df, range_len, range_mult, trend_len, hold_max):
    close = df["close"]
    dates, pos_in_session, is_last_bar, sess_range = _session_building_blocks(df)

    session_end_idx = df.index[is_last_bar]
    sess_range_end = sess_range.loc[session_end_idx]
    close_end = close.loc[session_end_idx]

    avg_range_prior = (
        sess_range_end.rolling(range_len, min_periods=range_len).mean().shift(1)
    )
    sma_trend_prior = (
        close_end.rolling(trend_len, min_periods=trend_len).mean().shift(1)
    )

    range_ratio_end = sess_range_end / avg_range_prior
    cond_end = (range_ratio_end < range_mult) & (close_end > sma_trend_prior)
    cond_end = cond_end.fillna(False)

    entries = pd.Series(False, index=df.index)
    entries.loc[session_end_idx] = cond_end.to_numpy()

    # Salida en el cierre de la primera barra de la sesion siguiente.
    exits = pos_in_session == 0
    exits = exits.copy()
    if len(exits) > 0:
        exits.iloc[0] = False  # no puede haber salida antes de cualquier entrada

    # Salida forzada tras hold_max barras si no hubo salida natural (ej. sesiones
    # irregulares con menos/mas de BARS_PER_SESSION barras).
    forced_exit = entries.shift(hold_max, fill_value=False)
    exits = exits | forced_exit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits