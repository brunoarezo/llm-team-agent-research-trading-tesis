import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tercio_cierre": (0.15, 0.5, "float"),
    "atr_n": (5, 30, "int"),
    "hist_n": (30, 150, "int"),
    "pct_vol_max": (0.5, 0.95, "float"),
}


def _pct_rank_last(arr):
    # fraccion de valores de la ventana estrictamente por debajo del ultimo valor
    last = arr[-1]
    if np.isnan(last):
        return np.nan
    return np.mean(arr < last)


def indicators(df, tercio_cierre, atr_n, hist_n, pct_vol_max):
    date = pd.Series(df.index.normalize(), index=df.index)

    # --- limites de sesion (causal): un dia empieza cuando la fecha cambia
    # respecto de la barra anterior (shift positivo = pasado, permitido)
    date_prev = date.shift(1)
    is_first_bar = (date != date_prev).fillna(True)

    # open de la sesion propagado hacia adelante solo con datos ya vistos
    day_open = df["open"].where(is_first_bar).ffill()

    # retorno de sesion hasta la barra actual (usa solo close actual y open
    # de la propia sesion, ya conocido)
    session_ret = df["close"] / day_open - 1.0

    # posicion del close dentro del rango de la propia barra (no usa nada
    # fuera de la barra actual)
    bar_range = (df["high"] - df["low"]).replace(0.0, np.nan)
    close_pos_in_bar = (df["close"] - df["low"]) / bar_range

    # numero de barra dentro del dia: cumcount es una cuenta corrida que solo
    # usa barras ya vistas (no future data)
    bar_num = df.groupby(date).cumcount()

    # tamaño tipico de sesion estimado SOLO con dias anteriores completos:
    # se calcula el total de barras por dia (nivel diario), se desplaza un
    # dia completo hacia adelante (lag, permitido) y se toma la mediana
    # expandida de dias estrictamente pasados
    daily_size = df.groupby(date).size()
    expected_size_full = daily_size.shift(1).expanding(min_periods=1).median()
    expected_bars = date.map(expected_size_full)

    is_last_bar = ((bar_num + 1) >= expected_bars).fillna(False)

    # --- ATR diario y su percentil, construidos a partir de barras diarias
    # ya cerradas y desplazados un dia completo antes de usarse intradia
    daily = df.groupby(date).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily_full = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_rank_full = atr_daily_full.rolling(hist_n, min_periods=hist_n).apply(
        _pct_rank_last, raw=True
    )

    # lag de un dia completo: durante el dia D solo se conoce el ATR/percentil
    # calculado con dias hasta D-1 inclusive
    atr_daily_lagged = atr_daily_full.shift(1)
    atr_rank_lagged = atr_rank_full.shift(1)

    atr_diario = date.map(atr_daily_lagged)
    atr_pct_rank = date.map(atr_rank_lagged)

    out = pd.DataFrame(index=df.index)
    out["session_ret"] = session_ret
    out["close_pos_in_bar"] = close_pos_in_bar
    out["is_first_bar"] = is_first_bar.astype(int)
    out["is_last_bar"] = is_last_bar.astype(int)
    out["atr_diario"] = atr_diario
    out["atr_pct_rank"] = atr_pct_rank
    return out


def generate_signals(df, tercio_cierre, atr_n, hist_n, pct_vol_max):
    ind = indicators(df, tercio_cierre, atr_n, hist_n, pct_vol_max)

    is_last_bar = ind["is_last_bar"].astype(bool)
    is_first_bar = ind["is_first_bar"].astype(bool)
    session_ret = ind["session_ret"]
    close_pos_in_bar = ind["close_pos_in_bar"]
    atr_pct_rank = ind["atr_pct_rank"]

    weak_close = (session_ret < 0) & (close_pos_in_bar <= tercio_cierre)
    vol_ok = atr_pct_rank <= pct_vol_max

    entries = (is_last_bar & weak_close & vol_ok).fillna(False)
    exits = is_first_bar.fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits