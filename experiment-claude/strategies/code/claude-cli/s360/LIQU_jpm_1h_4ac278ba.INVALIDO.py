import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_gap": (0.3, 2.5, "float"),
    "atr_window": (5, 30, "int"),
    "mult_tics": (0.5, 2.5, "float"),
}


def _session_keys(df):
    return pd.Series(df.index.date, index=df.index)


def _first_bar_mask(session_key):
    return session_key.ne(session_key.shift(1))


def _last_bar_mask(session_key):
    return session_key.ne(session_key.shift(-1))


def indicators(df, umbral_gap, atr_window, mult_tics):
    session_key = _session_keys(df)
    is_first = _first_bar_mask(session_key)
    is_last = _last_bar_mask(session_key)

    # Cierre de la última barra de la sesión anterior, propagado hacia adelante
    # usando solo información ya conocida (ffill, no bfill).
    prev_session_close = df["close"].where(is_last).shift(1).ffill()

    # Hueco de apertura: cierre de la primera barra del día vs cierre de la
    # última barra de la sesión anterior.
    first_bar_close = df["close"].where(is_first)
    gap = (first_bar_close / prev_session_close - 1.0)
    gap = gap.where(is_first).ffill()
    gap = gap.where(is_first, np.nan)  # valor propio solo en la 1a barra

    # True range relativo, calculado barra a barra (sin look-ahead).
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        (df["high"] - df["low"]),
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    tr_rel = tr / prev_close

    # ATR relativo medio de las PRIMERAS barras de cada sesión (excluyendo la
    # barra actual), usando solo historia pasada.
    tr_rel_first = tr_rel.where(is_first)
    atr_first_mean = tr_rel_first.rolling(atr_window, min_periods=atr_window).mean().shift(1)
    atr_first_mean = atr_first_mean.ffill()

    # Volumen (tics) de la primera barra, y su mediana histórica de primeras
    # barras anteriores (sin incluir la actual).
    vol_first = df["volume"].where(is_first)
    vol_first_median = vol_first.rolling(atr_window, min_periods=atr_window).median().shift(1)
    vol_first_median = vol_first_median.ffill()

    gap_ffill = gap.ffill()
    vol_first_ffill = vol_first.ffill()

    out = pd.DataFrame({
        "gap": gap_ffill,
        "atr_first_mean": atr_first_mean,
        "vol_first": vol_first_ffill,
        "vol_first_median": vol_first_median,
        "prev_session_close": prev_session_close,
        "is_first_bar": is_first,
        "is_last_bar": is_last,
    }, index=df.index)

    return out


def generate_signals(df, umbral_gap, atr_window, mult_tics):
    session_key = _session_keys(df)
    is_first = _first_bar_mask(session_key)
    is_last = _last_bar_mask(session_key)

    ind = indicators(df, umbral_gap, atr_window, mult_tics)
    gap = ind["gap"]
    atr_first_mean = ind["atr_first_mean"]
    vol_first = ind["vol_first"]
    vol_first_median = ind["vol_first_median"]
    prev_session_close = ind["prev_session_close"]

    # Hueco a la baja significativo (comparado con el ATR relativo medio de
    # primeras barras pasadas).
    gap_condicion = gap < (-umbral_gap * atr_first_mean)

    # Volumen de la primera barra NO extremo (sin flujo informado detrás).
    vol_condicion = vol_first <= (mult_tics * vol_first_median)

    # La señal nace en la primera barra (donde se conocen gap y volumen), pero
    # la entrada efectiva se ejecuta en la SEGUNDA barra de la sesión: se
    # desplaza un paso la condición calculada en la primera barra.
    señal_en_primera = gap_condicion & vol_condicion & is_first
    es_segunda_barra = is_first.shift(1).fillna(False)

    entries = (señal_en_primera.shift(1).fillna(False)) & es_segunda_barra

    # Salida: en el cierre de la última barra de la sesión, o si el precio
    # recupera (>=) el cierre de la sesión anterior.
    recupera_cierre_previo = df["close"] >= prev_session_close
    exits = is_last | recupera_cierre_previo

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    # Evitar que exits dispare en la misma barra de entrada antes de abrir
    # posición (no es estrictamente necesario filtrar aquí, el motor de
    # backtest gestiona el orden entry/exit por barra).
    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits