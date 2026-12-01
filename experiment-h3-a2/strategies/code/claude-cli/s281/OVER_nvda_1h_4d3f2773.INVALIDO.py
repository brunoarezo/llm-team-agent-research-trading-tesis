import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "vol_max": (0.01, 0.15, "float"),
    "umbral_caida": (0.02, 0.15, "float"),
}


def _session_features(df):
    """Calcula, sin usar información futura, el día calendario de cada barra
    y su posición dentro de la sesión (primera / última barra del día)."""
    day = pd.Series(df.index.date, index=df.index)

    # Primera barra del día: el día actual difiere del día de la barra anterior.
    # shift(1) sobre una Series desplaza VALORES (no requiere freq en el índice).
    prev_day = day.shift(1)
    is_first_bar = (day != prev_day)
    is_first_bar.iloc[0] = True

    # Posición y tamaño del grupo (estructura de calendario, no precios futuros):
    # saber que la sesión regular tiene un número fijo de barras es información
    # de calendario conocida de antemano, no un dato de precio del futuro.
    grp = df.groupby(day)
    bar_pos = grp.cumcount()
    group_size = day.map(day.value_counts())
    is_last_bar = (bar_pos + 1) == group_size

    open_of_day = grp["open"].transform("first")

    return day, is_first_bar, is_last_bar, open_of_day


def indicators(df, n_atr, vol_max, umbral_caida):
    day, is_first_bar, is_last_bar, open_of_day = _session_features(df)

    # Retorno de la sesión en curso, usando el cierre de la barra actual y la
    # apertura de la primera barra de ese mismo día (ambos ya materializados
    # en la barra actual).
    ret_sesion = (df["close"] - open_of_day) / open_of_day

    # ATR calculado exclusivamente con barras ya cerradas ANTERIORES a la actual.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.shift(1).rolling(window=n_atr, min_periods=n_atr).mean()
    atr_ratio = atr / prev_close

    out = pd.DataFrame(index=df.index)
    out["ret_sesion"] = ret_sesion
    out["atr_ratio"] = atr_ratio
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["open_of_day"] = open_of_day
    return out


def generate_signals(df, n_atr, vol_max, umbral_caida):
    day, is_first_bar, is_last_bar, open_of_day = _session_features(df)

    ret_sesion = (df["close"] - open_of_day) / open_of_day

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.shift(1).rolling(window=n_atr, min_periods=n_atr).mean()
    atr_ratio = atr / prev_close

    no_panico = ret_sesion > -umbral_caida
    baja_vol = atr_ratio < vol_max

    entries = (is_last_bar & no_panico & baja_vol).fillna(False)

    # Salida en el cierre de la primera barra de la sesión regular siguiente.
    # Como solo hay una entrada por día (última barra) y la barra inmediata
    # siguiente en los datos es la primera del día siguiente, esto también
    # acota naturalmente la tenencia a un máximo de 2 barras.
    exits = is_first_bar.fillna(False)
    exits.iloc[0] = False

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits