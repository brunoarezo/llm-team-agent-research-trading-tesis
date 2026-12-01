import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (5, 40, "int"),      # sesiones previas usadas para la mediana de rango de la ventana europea
    "range_mult": (0.5, 2.0, "float"), # múltiplo de la mediana de rango exigido para considerar "convicción"
    "min_return": (-0.005, 0.005, "float"),  # retorno mínimo de la ventana europea para disparar entrada
    "hold_bars": (2, 8, "int"),        # barras de 1h mantenidas tras la entrada
    "stop_buffer": (0.0, 0.02, "float"),     # colchón bajo el mínimo de la ventana europea para el stop
}


def _session_window_features(df):
    """
    Construye, por sesión (día calendario), los agregados de la ventana europea
    (barras con hora UTC 07:00..13:00 inclusive) y los ancla ÚNICAMENTE en la
    barra de las 13:00 UTC (última barra cerrada de la ventana). El resto de
    barras del día quedan en NaN para no exponer información de la ventana
    antes de que esté completamente formada.
    """
    idx = df.index
    hour = idx.hour
    window_mask = pd.Series(np.isin(hour, [7, 8, 9, 10, 11, 12, 13]), index=idx)
    session_end_mask = pd.Series(hour == 13, index=idx)

    date_norm = idx.normalize()

    win = df.loc[window_mask, ["open", "high", "low", "close"]].copy()
    win["date"] = date_norm[window_mask.values]

    daily = win.groupby("date").agg(
        w_open=("open", "first"),
        w_high=("high", "max"),
        w_low=("low", "min"),
        w_close=("close", "last"),
        w_n=("close", "size"),
    )
    full_daily = daily[daily["w_n"] == 7]  # exige la ventana completa (7 barras horarias)

    mapped = full_daily.reindex(date_norm)
    mapped.index = idx

    window_open = mapped["w_open"].where(session_end_mask)
    window_high = mapped["w_high"].where(session_end_mask)
    window_low = mapped["w_low"].where(session_end_mask)
    window_close = mapped["w_close"].where(session_end_mask)

    window_return = window_close / window_open - 1.0
    window_range_pct = (window_high - window_low) / window_open

    return window_return, window_range_pct, window_low, session_end_mask


def indicators(df, n_lookback, range_mult, min_return, hold_bars, stop_buffer):
    window_return, window_range_pct, window_low, session_end_mask = _session_window_features(df)

    # mediana de rango de las N sesiones PREVIAS (excluye la sesión actual vía shift(1), causal)
    session_range_vals = window_range_pct.dropna()
    median_range_prior_sessions = (
        session_range_vals.rolling(window=n_lookback, min_periods=n_lookback)
        .median()
        .shift(1)
    )
    median_range_prior = median_range_prior_sessions.reindex(df.index)

    window_low_ffill = window_low.ffill()
    stop_level = window_low_ffill * (1.0 - stop_buffer)

    out = pd.DataFrame(index=df.index)
    out["window_return"] = window_return
    out["window_range_pct"] = window_range_pct
    out["median_range_prior"] = median_range_prior
    out["range_threshold"] = range_mult * median_range_prior
    out["window_low_ffill"] = window_low_ffill
    out["stop_level"] = stop_level
    out["min_return_threshold"] = min_return
    return out


def generate_signals(df, n_lookback, range_mult, min_return, hold_bars, stop_buffer):
    ind = indicators(df, n_lookback, range_mult, min_return, hold_bars, stop_buffer)

    has_signal_data = ind["window_return"].notna() & ind["median_range_prior"].notna()

    entries = (
        has_signal_data
        & (ind["window_return"] > min_return)
        & (ind["window_range_pct"] > ind["range_threshold"])
    )
    entries = entries.fillna(False).astype(bool)

    # salida temporal: hold_bars barras después de la entrada (causal, shift positivo)
    hold_exit = entries.shift(hold_bars).fillna(False).astype(bool)

    # salida por stop: precio cae por debajo del mínimo de la ventana europea (con colchón)
    stop_exit = (df["close"] < ind["stop_level"]).fillna(False).astype(bool)

    exits = (hold_exit | stop_exit).fillna(False).astype(bool)

    return entries, exits