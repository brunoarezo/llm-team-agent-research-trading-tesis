import numpy as np
import pandas as pd

PARAM_SPACE = {
    "drop_len": (5, 30, "int"),
    "drop_mult": (1.0, 3.0, "float"),
    "vol_len": (10, 60, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, drop_len, drop_mult, vol_len, hold_bars):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    returns = close.pct_change()

    # Caída forzada: retorno acumulado de las últimas drop_len barras (incluye la actual)
    cum_drop = returns.rolling(drop_len).sum()

    # Volatilidad de ese retorno acumulado, medida sobre vol_len barras
    drop_vol_std = cum_drop.rolling(vol_len).std()

    # Umbral dinámico de caída forzada
    drop_threshold = -drop_mult * drop_vol_std

    # Mediana de volumen de las vol_len barras PREVIAS (excluye la barra actual)
    volume_median_prev = volume.shift(1).rolling(vol_len).median()

    # Mínimo de low de las drop_len barras PREVIAS (excluye la barra actual)
    prior_low_min = low.shift(1).rolling(drop_len).min()

    # EMA de salida (normalización), span = vol_len/2
    ema_span = max(2, int(vol_len // 2))
    ema_exit = close.ewm(span=ema_span, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["returns"] = returns
    out["cum_drop"] = cum_drop
    out["drop_vol_std"] = drop_vol_std
    out["drop_threshold"] = drop_threshold
    out["volume"] = volume
    out["volume_median_prev"] = volume_median_prev
    out["low"] = low
    out["prior_low_min"] = prior_low_min
    out["close"] = close
    out["ema_exit"] = ema_exit
    return out


def generate_signals(df, drop_len, drop_mult, vol_len, hold_bars):
    ind = indicators(df, drop_len, drop_mult, vol_len, hold_bars)

    # Entrada: caída forzada + agotamiento de volumen + sin nuevo mínimo frente a lo previo
    cond_drop = ind["cum_drop"] < ind["drop_threshold"]
    cond_vol_exhaustion = ind["volume"] < ind["volume_median_prev"]
    cond_no_new_low = ind["low"] > ind["prior_low_min"]

    entries = (cond_drop & cond_vol_exhaustion & cond_no_new_low).fillna(False)

    # Salida por normalización: close vuelve por encima de la EMA
    exit_target = ind["close"] > ind["ema_exit"]

    # Salida por stop lógico: nuevo mínimo por debajo del mínimo previo de la ventana (flujo forzado continúa)
    exit_stop = ind["low"] <= ind["prior_low_min"]

    # Salida por tiempo: hold_bars barras desde la última entrada sin resolución
    entry_groups = entries.cumsum()
    bars_since_entry = df.groupby(entry_groups).cumcount()
    has_had_entry = entry_groups > 0
    exit_time = (bars_since_entry >= hold_bars) & has_had_entry

    exits = (exit_target | exit_stop | exit_time).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits