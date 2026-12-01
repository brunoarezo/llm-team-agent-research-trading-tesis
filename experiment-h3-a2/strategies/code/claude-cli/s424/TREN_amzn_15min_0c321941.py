import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "morning_bars": (4, 12, "int"),
    "entry_cutoff": (8, 24, "int"),
    "up_pct": (0.001, 0.015, "float"),
    "stop_pct": (0.005, 0.03, "float"),
}

# Hora de cierre de la última barra de 15min de la sesión regular NYSE
# (9:30-16:00 -> barras en 9:30,9:45,...,15:45). Es un dato de calendario
# fijo, conocido de antemano, no derivado de precios futuros.
_LAST_BAR_TIME = pd.Timestamp("15:45:00").time()


def _session_key(df):
    # Clave de sesión por fecha calendario, a partir del propio índice.
    return pd.Series(df.index.date, index=df.index)


def indicators(df, morning_bars, entry_cutoff, up_pct, stop_pct):
    close = df["close"]
    volume = df["volume"]
    open_ = df["open"]

    session = _session_key(df)

    # Número de barra dentro de la sesión, contado solo con barras ya vistas
    # (cumcount no usa información futura).
    bar_idx = close.groupby(session).cumcount().astype(float)

    # Precio de apertura de la sesión (primera barra), disponible desde el
    # inicio de la sesión en adelante.
    session_open = open_.groupby(session).transform("first")
    ret_from_open = close / session_open - 1.0

    # VWAP acumulado intradía: solo usa barras pasadas y la actual (cumsum).
    pv = close * volume
    cum_pv = pv.groupby(session).cumsum()
    cum_vol = volume.groupby(session).cumsum().replace(0.0, np.nan)
    cum_vwap = cum_pv / cum_vol

    # Marca de última barra de la sesión: comparación con una hora de reloj
    # fija (dato de calendario), no con filas futuras.
    is_last_bar = pd.Series(
        [1.0 if t == _LAST_BAR_TIME else 0.0 for t in df.index.time],
        index=df.index,
    )

    # Condición cruda de entrada (ver generate_signals) usada para derivar
    # el precio de entrada de la sesión y así poder exponer el retorno
    # desde la entrada como indicador continuo.
    cond_entry_raw = (
        (bar_idx >= morning_bars)
        & (bar_idx <= entry_cutoff)
        & (ret_from_open > up_pct)
        & (close > cum_vwap)
    )
    first_entry_rank = cond_entry_raw.groupby(session).cumsum()
    entries_flag = cond_entry_raw & (first_entry_rank == 1)

    # Precio de entrada propagado hacia adelante (ffill solo usa el pasado).
    entry_price = close.where(entries_flag).groupby(session).ffill()
    ret_since_entry = close / entry_price - 1.0

    out = pd.DataFrame(
        {
            "bar_idx": bar_idx,
            "ret_from_open": ret_from_open,
            "cum_vwap": cum_vwap,
            "ret_since_entry": ret_since_entry,
            "is_last_bar": is_last_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, morning_bars, entry_cutoff, up_pct, stop_pct):
    close = df["close"]
    ind = indicators(df, morning_bars, entry_cutoff, up_pct, stop_pct)
    session = _session_key(df)

    cond_entry_raw = (
        (ind["bar_idx"] >= morning_bars)
        & (ind["bar_idx"] <= entry_cutoff)
        & (ind["ret_from_open"] > up_pct)
        & (close > ind["cum_vwap"])
    )
    # Solo la primera vez que se cumple la condición en la sesión
    # (equivalente a "aún no hay posición abierta en la sesión").
    first_entry_rank = cond_entry_raw.groupby(session).cumsum()
    entries = (cond_entry_raw & (first_entry_rank == 1)).fillna(False)

    exits = (
        (ind["is_last_bar"] > 0.5)
        | (close < ind["cum_vwap"])
        | (ind["ret_since_entry"] < -stop_pct)
    ).fillna(False)

    return entries, exits