import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_atr": (0.15, 1.5, "float"),
    "abs_frac": (0.2, 0.8, "float"),
    "vol_mult": (0.7, 2.5, "float"),
    "ma_regimen": (10, 100, "int"),
    "stop_atr": (0.3, 2.5, "float"),
}

# Fracción fija del tamaño del gap usada como objetivo de recuperación.
_OBJ_FRAC = 0.5
# Nº de barras horarias de una sesión regular (aprox. 6.5h -> 7 barras 1h).
_BARS_PER_SESSION = 7
_ATR_PERIOD = 14


def _session_day(df):
    return pd.Series(df.index.normalize(), index=df.index)


def indicators(df, gap_atr, abs_frac, vol_mult, ma_regimen, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    volume = df["volume"]

    day = _session_day(df)

    # Primera barra de cada sesión (causal: solo compara con la barra anterior).
    first_bar = day.ne(day.shift(1))
    first_bar.iloc[0] = True

    # Nº de barra dentro de la sesión (0 = primera barra).
    bar_num = df.groupby(day).cumcount()

    # ATR(14) sobre barras horarias.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    # Régimen: SMA sobre cierres horarios.
    sma_regime = close.rolling(ma_regimen, min_periods=ma_regimen).mean()

    # Cierre de la sesión anterior, disponible antes de que abra la sesión actual.
    sess_close = close.groupby(day).transform("last")
    # Serie diaria (una fila por sesión) con el último cierre de cada sesión.
    daily_close = sess_close.groupby(day).first()
    prev_sess_close = daily_close.shift(1)
    prev_sess_close_map = day.map(prev_sess_close)

    # Apertura de la sesión actual (constante dentro de la sesión, conocida ya
    # en la primera barra).
    sess_open = open_.groupby(day).transform("first")

    # Tamaño del gap (positivo si es bajista).
    gap_size = prev_sess_close_map - sess_open

    # Fracción de absorción de la primera barra (rango propio de esa barra).
    bar_range = (high - low).replace(0.0, np.nan)
    abs_frac_value = (close - low) / bar_range

    # Volumen de la primera barra vs mediana de las 60 sesiones previas.
    fb_volume = volume.where(first_bar)
    fb_series = fb_volume.dropna()
    median_prev60 = fb_series.rolling(60, min_periods=10).median().shift(1)
    median_prev60_full = median_prev60.reindex(df.index)
    vol_ratio = fb_volume / median_prev60_full

    # Niveles de salida, constantes dentro de cada sesión.
    sess_first_low = low.groupby(day).transform("first")
    sess_atr_entry = atr.groupby(day).transform("first")
    target_level = prev_sess_close_map - _OBJ_FRAC * gap_size
    stop_level = sess_first_low - stop_atr * sess_atr_entry

    out = pd.DataFrame(index=df.index)
    out["first_bar"] = first_bar.astype(float)
    out["bar_num"] = bar_num.astype(float)
    out["atr"] = atr
    out["sma_regime"] = sma_regime
    out["gap_size"] = gap_size
    out["abs_frac_value"] = abs_frac_value
    out["vol_ratio"] = vol_ratio
    out["prev_sess_close"] = prev_sess_close_map
    out["target_level"] = target_level
    out["stop_level"] = stop_level
    return out


def generate_signals(df, gap_atr, abs_frac, vol_mult, ma_regimen, stop_atr):
    ind = indicators(df, gap_atr, abs_frac, vol_mult, ma_regimen, stop_atr)
    close = df["close"]

    day = _session_day(df)
    first_bar = ind["first_bar"] > 0.5
    bar_num = ind["bar_num"]

    gap_bajista = ind["gap_size"] > (gap_atr * ind["atr"])
    absorcion = ind["abs_frac_value"] >= abs_frac
    volumen_ok = ind["vol_ratio"] > vol_mult
    regimen_ok = close > ind["sma_regime"]

    entries = (
        first_bar
        & gap_bajista
        & absorcion
        & volumen_ok
        & regimen_ok
    ).fillna(False)

    last_bar_sesion = bar_num == (_BARS_PER_SESSION - 1)
    objetivo_alcanzado = close >= ind["target_level"]
    stop_alcanzado = close < ind["stop_level"]

    exits = (
        (~first_bar)
        & (last_bar_sesion | objetivo_alcanzado | stop_alcanzado)
    ).fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits