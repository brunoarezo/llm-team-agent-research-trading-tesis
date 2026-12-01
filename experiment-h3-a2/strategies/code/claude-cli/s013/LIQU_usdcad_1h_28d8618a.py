import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_med": (5, 30, "int"),
    "k_tr": (1.2, 4.0, "float"),
    "k_vol": (1.2, 4.0, "float"),
    "decile_thresh": (0.6, 0.98, "float"),
    "n_hold": (5, 60, "int"),
}


def indicators(df, n_med, k_tr, k_vol, decile_thresh, n_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # Rango verdadero (TR) de la barra actual, calculado solo con datos
    # de la barra actual y el cierre previo (ya conocido).
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Medianas de referencia calculadas SOLO con las n_med barras previas
    # (shift(1) evita usar el TR/volumen de la propia barra en su umbral).
    tr_median = tr.rolling(window=n_med, min_periods=n_med).median().shift(1)
    vol_median = volume.rolling(window=n_med, min_periods=n_med).median().shift(1)

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range  # posición del cierre en su propio rango

    tr_ratio = tr / tr_median
    vol_ratio = volume / vol_median

    impact_bar = (
        (tr > k_tr * tr_median)
        & (volume > k_vol * vol_median)
        & (close_position >= decile_thresh)
    ).fillna(False)

    # Niveles de la última barra de impacto conocida, propagados hacia
    # adelante (solo con información pasada) para poder evaluar objetivo/stop
    # en las barras posteriores.
    impact_high = high.where(impact_bar).ffill()
    impact_low = low.where(impact_bar).ffill()
    impact_close = close.where(impact_bar).ffill()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["tr_median"] = tr_median
    out["vol_median"] = vol_median
    out["close_position"] = close_position
    out["tr_ratio"] = tr_ratio
    out["vol_ratio"] = vol_ratio
    out["impact_bar"] = impact_bar.astype(int)
    out["impact_high"] = impact_high
    out["impact_low"] = impact_low
    out["impact_close"] = impact_close
    return out


def generate_signals(df, n_med, k_tr, k_vol, decile_thresh, n_hold):
    ind = indicators(df, n_med, k_tr, k_vol, decile_thresh, n_hold)
    close = df["close"]

    impact_bar = ind["impact_bar"].astype(bool)

    # Confirmación: la barra siguiente a la de impacto ya cerró y su cierre
    # quedó por debajo del cierre de la barra de impacto (la continuación
    # fracasó). Todo esto se conoce en el momento del cierre de esa barra.
    prev_impact = impact_bar.shift(1).fillna(False)
    prev_close_of_impact = close.shift(1)
    confirm_fail = prev_impact & (close < prev_close_of_impact)

    entries = confirm_fail.fillna(False)

    impact_high = ind["impact_high"]
    impact_low = ind["impact_low"]

    target_exit = (close > impact_high).fillna(False)
    stop_exit = (close < impact_low).fillna(False)

    # Salida por tiempo: número de barras transcurridas desde la última
    # señal de entrada (0 en la propia barra de entrada).
    entry_group = entries.cumsum()
    has_entry = entry_group > 0
    bars_since_entry = entry_group.groupby(entry_group).cumcount()
    time_exit = has_entry & (bars_since_entry >= n_hold)

    exits = (target_exit | stop_exit | time_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits