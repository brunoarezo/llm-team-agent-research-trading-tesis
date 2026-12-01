import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "barras_cierre": (1, 4, "int"),
    "umbral_caida": (0.005, 0.05, "float"),
    "mult_volumen": (1.0, 3.0, "float"),
    "dias_media": (5, 30, "int"),
    "hold_max": (2, 10, "int"),
}


def _session_id(df):
    # Un id de sesion por dia natural (asume que el df ya trae solo
    # barras de sesion regular, 1h, con 7 barras por sesion).
    return pd.Series(df.index.normalize(), index=df.index)


def indicators(df, barras_cierre, umbral_caida, mult_volumen, dias_media, hold_max):
    session_id = _session_id(df)

    bar_index_in_session = session_id.groupby(session_id).cumcount()
    bar_index_in_session = pd.Series(
        df.groupby(session_id).cumcount().values, index=df.index
    )

    first_open = df.groupby(session_id)["open"].transform("first")
    session_return = df["close"] / first_open - 1.0

    cum_vol_session = df.groupby(session_id)["volume"].cumsum()

    # Volumen total de cada sesion, conocido solo al cierre de esa sesion.
    daily_total_vol = df.groupby(session_id)["volume"].sum()
    daily_total_vol = daily_total_vol[~daily_total_vol.index.duplicated()]

    # Media de volumen de las `dias_media` sesiones PREVIAS ya cerradas
    # (shift(1) antes del rolling evita usar la sesion en curso).
    avg_prev_vol_daily = (
        daily_total_vol.shift(1).rolling(dias_media, min_periods=dias_media).mean()
    )

    avg_prev_vol = session_id.map(avg_prev_vol_daily)
    avg_prev_vol.index = df.index

    vol_ratio = cum_vol_session / avg_prev_vol

    out = pd.DataFrame(
        {
            "bar_index_in_session": bar_index_in_session.values,
            "session_return": session_return.values,
            "cum_vol_session": cum_vol_session.values,
            "avg_prev_vol": avg_prev_vol.values,
            "vol_ratio": vol_ratio.values,
        },
        index=df.index,
    )
    return out


def generate_signals(df, barras_cierre, umbral_caida, mult_volumen, dias_media, hold_max):
    ind = indicators(df, barras_cierre, umbral_caida, mult_volumen, dias_media, hold_max)

    bar_index_in_session = ind["bar_index_in_session"]
    session_return = ind["session_return"]
    vol_ratio = ind["vol_ratio"]

    bars_por_sesion = 7
    umbral_indice = bars_por_sesion - barras_cierre

    entries = (
        (bar_index_in_session >= umbral_indice)
        & (session_return < -umbral_caida)
        & (vol_ratio > mult_volumen)
    )
    entries = entries.fillna(False)

    n = len(df)
    idx_array = np.arange(n)
    entry_positions = np.where(entries.values, idx_array, np.nan)
    last_entry_idx = pd.Series(entry_positions, index=df.index).ffill()
    bars_since_entry = idx_array - last_entry_idx.values

    primera_barra_sesion = bar_index_in_session.values == 0
    hold_excedido = np.where(
        np.isnan(last_entry_idx.values), False, bars_since_entry >= hold_max
    )

    exits = pd.Series(primera_barra_sesion | hold_excedido, index=df.index)
    exits = exits.fillna(False)

    return entries.astype(bool), exits.astype(bool)