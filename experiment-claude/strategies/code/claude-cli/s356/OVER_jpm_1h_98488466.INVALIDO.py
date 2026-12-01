import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (5, 40, "int"),       # dias para la vol realizada diaria
    "vol_rank_window": (20, 150, "int"),  # ventana de dias para el percentil
    "vol_pct": (0.1, 0.9, "float"),       # percentil maximo admitido para entrar
}


def _session_day_id(df):
    # Identificador de dia de calendario para agrupar barras intradia en sesiones.
    return pd.Series(df.index.normalize(), index=df.index)


def _daily_close_series(df):
    # Cierre diario = ultimo close observado dentro de cada dia de calendario.
    day_id = _session_day_id(df)
    daily_close = df["close"].groupby(day_id).last()
    daily_close.index = pd.to_datetime(daily_close.index)
    return daily_close.sort_index()


def _rolling_percentile_rank(series, window):
    # Percentil (0-1) del ultimo valor de la ventana respecto a los `window`
    # valores mas recientes, incluido el propio. No usa nada posterior.
    def _rank(x):
        last = x.iloc[-1]
        if np.isnan(last):
            return np.nan
        valid = x.dropna()
        if len(valid) == 0:
            return np.nan
        return float((valid <= last).mean())

    return series.rolling(window, min_periods=window).apply(_rank, raw=False)


def _compute_vol_and_rank(df, vol_lookback, vol_rank_window):
    daily_close = _daily_close_series(df)
    daily_ret = daily_close.pct_change()
    daily_vol = daily_ret.rolling(vol_lookback, min_periods=vol_lookback).std()
    daily_rank = _rolling_percentile_rank(daily_vol, vol_rank_window)

    # Se desplaza un dia: al entrar en la ultima barra de hoy solo pueden
    # usarse dias de calendario estrictamente anteriores ya materializados.
    daily_vol_closed = daily_vol.shift(1)
    daily_rank_closed = daily_rank.shift(1)

    day_id = _session_day_id(df)
    day_id_dt = pd.to_datetime(day_id.values)

    vol_h = pd.Series(
        pd.Series(daily_vol_closed.reindex(day_id_dt).values, index=df.index)
    )
    rank_h = pd.Series(
        pd.Series(daily_rank_closed.reindex(day_id_dt).values, index=df.index)
    )
    return vol_h, rank_h


def _is_last_bar_of_session(df):
    day_id = _session_day_id(df)
    next_day_id = day_id.shift(-1)
    # La barra actual es la ultima de su sesion cuando la barra siguiente
    # pertenece a otra fecha (o no existe barra siguiente, fin de la serie).
    is_last = (next_day_id != day_id) | next_day_id.isna()
    return is_last


def indicators(df, vol_lookback, vol_rank_window, vol_pct):
    vol_h, rank_h = _compute_vol_and_rank(df, vol_lookback, vol_rank_window)
    is_last_bar = _is_last_bar_of_session(df).astype(float)

    out = pd.DataFrame(index=df.index)
    out["daily_vol"] = vol_h
    out["vol_percentile"] = rank_h
    out["is_last_bar_of_session"] = is_last_bar
    out["vol_pct_threshold"] = vol_pct
    return out


def generate_signals(df, vol_lookback, vol_rank_window, vol_pct):
    ind = indicators(df, vol_lookback, vol_rank_window, vol_pct)

    is_last_bar = ind["is_last_bar_of_session"] > 0.5
    vol_percentile = ind["vol_percentile"]

    low_vol_regime = vol_percentile <= vol_pct

    entries = is_last_bar & low_vol_regime & vol_percentile.notna()
    entries = entries.fillna(False)

    # Salida incondicional en el cierre de la primera barra de la sesion
    # siguiente: exactamente una barra despues de cada entrada.
    exits = entries.shift(1, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits