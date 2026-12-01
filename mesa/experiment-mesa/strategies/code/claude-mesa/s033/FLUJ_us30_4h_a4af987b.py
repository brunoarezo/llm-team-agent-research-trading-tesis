import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (6, 12, "int"),
    "body_fill_max": (0.42, 0.54, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, w, body_fill_max):
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    close = df["close"]

    # ATR20 estandar, calculado hasta la barra actual (sin fuga de futuro)
    tr = _true_range(df)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    # ATR20 "congelado" antes de que empiece la ventana de w barras:
    # para la barra de decision t, usa el ATR calculado hasta t-w
    atr_shifted = atr20.shift(w)

    # Cierre de hace w barras (inicio de la ventana)
    close_t_w = close.shift(w)

    # Magnitud de la caida en la ventana (en unidades del ATR congelado)
    drop_vs_atr = (close_t_w - close) / atr_shifted

    # Textura: body/range por barra, sin signo, excluyendo rango nulo
    rng = high - low
    body = (close - open_).abs()
    body_fill = body / rng
    body_fill = body_fill.where(rng > 0, np.nan)

    # Promedio movil de w barras (incluye la barra de decision), ignorando NaN
    body_fill_mean = body_fill.rolling(window=w, min_periods=1).mean()

    out = pd.DataFrame(
        {
            "atr20": atr20,
            "atr_shifted": atr_shifted,
            "close_t_w": close_t_w,
            "drop_vs_atr": drop_vs_atr,
            "body_fill": body_fill,
            "body_fill_mean": body_fill_mean,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w, body_fill_max):
    ind = indicators(df, w, body_fill_max)

    close = df["close"].values
    atr20 = ind["atr20"].values
    atr_shifted = ind["atr_shifted"].values
    close_t_w = ind["close_t_w"].values
    body_fill_mean = ind["body_fill_mean"].values

    n = len(df)

    valid = (
        ~np.isnan(atr_shifted)
        & ~np.isnan(close_t_w)
        & ~np.isnan(body_fill_mean)
        & ~np.isnan(atr20)
    )

    magnitude_cond = valid & (close <= (close_t_w - 1.25 * atr_shifted))
    texture_cond = valid & (body_fill_mean <= body_fill_max)
    raw_entry = magnitude_cond & texture_cond

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            c = close[i]
            stop_price = entry_price - 2.0 * entry_atr
            target_price = entry_price + 1.5 * entry_atr

            hit_time = bars_in_pos >= 8
            hit_stop = c <= stop_price
            hit_target = c >= target_price

            if hit_time or hit_stop or hit_target:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_pos = 0
            # no reentrada en la misma barra en que se cierra la posicion
            continue

        if raw_entry[i]:
            entries[i] = True
            in_position = True
            entry_price = close[i]
            entry_atr = atr20[i]
            bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits