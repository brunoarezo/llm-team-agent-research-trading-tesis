import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (50, 250, "int"),
    "entry_hour_idx": (1, 5, "int"),
    "ret_thr": (0.001, 0.02, "float"),
    "tp_pct": (0.005, 0.05, "float"),
    "hold_max": (5, 30, "int"),
}

# Numero de barras de 1h que contiene la sesion de contado americana
# (9:30-16:00 ET => 6.5h => 7 barras horarias). Es un hecho de calendario,
# no un parametro libre a optimizar.
_SESSION_BARS = 7


def indicators(df, sma_n, entry_hour_idx, ret_thr, tp_pct, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    # Clave de dia (solo usa la fecha calendario de cada timestamp, no
    # informacion de barras futuras).
    day_key = pd.Series(df.index.date, index=df.index)

    # Posicion de la barra dentro de la sesion (0 = primera barra del dia).
    # cumcount solo mira hacia atras dentro de cada grupo, es causal.
    bar_pos = df.groupby(day_key).cumcount().astype(float)

    # Apertura de la sesion: el primer 'open' del dia, que ya es conocido
    # para todas las barras posteriores del mismo dia (no usa el futuro).
    session_open = df.groupby(day_key)["open"].transform("first")

    # Retorno acumulado de la sesion hasta la barra actual (ya cerrada).
    intraday_ret = close / session_open - 1.0

    # Posicion relativa del cierre dentro del rango de la propia barra.
    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng

    # Media movil de largo plazo (estructura de fondo). Solo mira hacia atras.
    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["bar_pos"] = bar_pos
    out["intraday_ret"] = intraday_ret
    out["close_pos"] = close_pos
    out["dist_to_entry_hour"] = bar_pos - float(entry_hour_idx)
    # dejamos constancia de estos parametros aunque no alteren indicadores
    # continuos: afectan a las salidas en generate_signals.
    out.attrs["ret_thr"] = ret_thr
    out.attrs["tp_pct"] = tp_pct
    out.attrs["hold_max"] = hold_max
    return out


def generate_signals(df, sma_n, entry_hour_idx, ret_thr, tp_pct, hold_max):
    ind = indicators(df, sma_n, entry_hour_idx, ret_thr, tp_pct, hold_max)
    close = df["close"]

    struct_up = close > ind["sma"]
    at_entry_bar = ind["bar_pos"] == float(entry_hour_idx)
    intraday_dip = ind["intraday_ret"] < -ret_thr
    lower_third = ind["close_pos"] <= (1.0 / 3.0)

    entries = (struct_up & at_entry_bar & intraday_dip & lower_third)
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    idx_arr = np.arange(n)

    # 1) Salida "natural": cierre de la ultima barra de la sesion del dia
    # siguiente. Como todas las entradas ocurren en la misma posicion fija
    # dentro de la sesion (entry_hour_idx), el numero de barras hasta esa
    # ultima barra del dia siguiente es constante y se puede obtener
    # desplazando la propia serie de entradas hacia adelante en el tiempo
    # (shift positivo => solo usa historia pasada, no el futuro).
    n_hold_session = int(2 * _SESSION_BARS - 1 - entry_hour_idx)
    session_end_exit = entries.shift(n_hold_session, fill_value=False)

    # 2) Take profit: precio sube mas de tp_pct desde el precio de entrada
    # vigente (ultimo precio de entrada conocido, propagado hacia adelante
    # solo con informacion pasada mediante ffill).
    entry_price_marker = np.where(entries.values, close.values, np.nan)
    entry_price = pd.Series(entry_price_marker, index=df.index).ffill()
    tp_exit_raw = close.values >= entry_price.values * (1.0 + tp_pct)
    tp_exit = pd.Series(
        np.where(np.isnan(entry_price.values), False, tp_exit_raw),
        index=df.index,
    )

    # 3) Salida forzada tras hold_max barras desde la entrada vigente.
    entry_bar_marker = np.where(entries.values, idx_arr.astype(float), np.nan)
    entry_bar_idx = pd.Series(entry_bar_marker, index=df.index).ffill()
    bars_since_entry = idx_arr - entry_bar_idx.values
    hold_exit_raw = bars_since_entry >= hold_max
    hold_exit = pd.Series(
        np.where(np.isnan(entry_bar_idx.values), False, hold_exit_raw),
        index=df.index,
    )

    exits = (session_end_exit | tp_exit | hold_exit)
    exits = exits.fillna(False).astype(bool)

    return entries, exits