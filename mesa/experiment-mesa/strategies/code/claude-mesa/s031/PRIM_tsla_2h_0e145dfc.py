import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d": (30, 200, "int"),    # caida minima intrabarra desde la apertura, en puntos basicos
    "h": (1, 3, "int"),       # numero de barras posteriores a la entrada para la salida normal
    "g": (50, 250, "int"),    # objetivo de ganancia para salida anticipada, en puntos basicos
}


def _session_date(df):
    # Clave de sesion: solo usa la propia marca de tiempo de la barra, nada futuro.
    return pd.Series(df.index.normalize(), index=df.index)


def _bar_position(df):
    # Posicion de la barra DENTRO de su propia sesion, contando solo barras
    # anteriores (o la propia). pandas.cumcount() es estrictamente causal:
    # para la fila i solo mira filas con indice <= i del mismo grupo, nunca
    # necesita saber cuantas barras tendra la sesion en total.
    date_key = df.index.normalize()
    position = df.groupby(date_key).cumcount()
    return pd.Series(position.values, index=df.index)


def indicators(df, d, h, g):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    rng = (high - low).replace(0.0, np.nan)

    bar_position = _bar_position(df)

    # Caida intrabarra desde la propia apertura (continuo), solo con datos de la barra actual.
    drop_bps = (open_ - low) / open_ * 10000.0

    # Umbral de caida (continuo, depende de d) para comparar contra drop_bps.
    drop_threshold_bps = pd.Series(float(d), index=df.index)

    # Posicion del cierre dentro del rango de la barra, 0 = minimo, 1 = maximo (continuo).
    close_pos_in_range = (close - low) / rng
    close_pos_in_range = close_pos_in_range.fillna(0.0)

    # Nivel de precio objetivo (continuo, depende de g) si esta barra fuera la entrada.
    target_price_if_entry = close * (1.0 + g / 10000.0)

    # Offset (en barras) en el que caeria la salida normal si esta barra fuera la entrada (depende de h).
    normal_exit_offset = pd.Series(float(h), index=df.index)

    out = pd.DataFrame(
        {
            "bar_position": bar_position.astype(float),
            "drop_bps": drop_bps,
            "drop_threshold_bps": drop_threshold_bps,
            "close_pos_in_range": close_pos_in_range,
            "target_price_if_entry": target_price_if_entry,
            "normal_exit_offset": normal_exit_offset,
        },
        index=df.index,
    )
    return out


def generate_signals(df, d, h, g):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    rng = high - low

    date_key = _session_date(df)
    bar_position = _bar_position(df)

    THIRD = 1.0 / 3.0  # constante fija, no forma parte de la rejilla

    is_second_bar = bar_position.eq(1)
    drop_cond = low <= open_ * (1.0 - d / 10000.0)
    close_upper_third = close >= (high - rng * THIRD)
    # tsla no trae barras de medianoche (fraccion 0); guardia generica y causal.
    not_midnight = pd.Series(df.index.hour != 0, index=df.index)

    entries = is_second_bar & drop_cond & close_upper_third & not_midnight
    entries = entries.fillna(False).astype(bool)

    # Precio de entrada (solo definido en las barras que SI son entrada).
    entry_price = close.where(entries)

    # --- Salida normal: cierre de la barra h-esima posterior a la entrada,
    #     dentro de la MISMA sesion. shift(h) con h>0 solo trae informacion
    #     de barras PASADAS respecto de la fila evaluada: es causal.
    entry_flag_shifted = entries.shift(h).fillna(False).astype(bool)
    same_day_normal = date_key.eq(date_key.shift(h))
    normal_exit = entry_flag_shifted & same_day_normal

    # --- Salida anticipada: el precio alcanza entrada + g puntos basicos en
    #     cualquier barra entre la entrada (exclusive) y la h-esima (inclusive).
    #     Para cada offset k (1..h), shift(k) trae el precio/fecha de ENTRADA
    #     que quedo k barras atras -- siempre pasado respecto de la fila actual.
    early_exit = pd.Series(False, index=df.index)
    for k in range(1, h + 1):
        shifted_entry_price = entry_price.shift(k)
        same_day_k = date_key.eq(date_key.shift(k))
        has_entry_k_back = shifted_entry_price.notna()
        target_hit = high >= shifted_entry_price * (1.0 + g / 10000.0)
        early_exit = early_exit | (has_entry_k_back & same_day_k & target_hit)

    exits = (normal_exit | early_exit).fillna(False).astype(bool)

    return entries, exits