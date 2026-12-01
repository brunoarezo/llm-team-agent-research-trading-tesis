import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (5, 20, "int"),
    "vol_k": (1.2, 3.0, "float"),
    "look_back": (3, 20, "int"),
    "hold_bars": (2, 20, "int"),
}


def _compute(df, vol_n, vol_k, look_back):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    vol_corta = log_ret.rolling(window=vol_n, min_periods=vol_n).std()
    vol_larga = log_ret.rolling(window=vol_n * 5, min_periods=vol_n * 5).std()
    ratio = vol_corta / vol_larga

    # Pico de volatilidad: la corta superó vol_k veces la larga
    spike = (ratio > vol_k).astype(float)

    # Hubo pico en alguna de las `look_back` barras PREVIAS (no incluye la actual)
    pico_reciente_raw = spike.shift(1).rolling(window=look_back, min_periods=1).max()
    pico_reciente = (pico_reciente_raw > 0).fillna(False)

    # La expansión ya remitió: la corta ha vuelto por debajo de la larga
    expansion_remitio = (vol_corta < vol_larga).fillna(False)

    # Momentum de confirmación: cierre actual por encima del cierre de hace look_back barras
    momentum = (close > close.shift(look_back)).fillna(False)

    spike_bool = spike.astype(bool)

    return vol_corta, vol_larga, ratio, pico_reciente, expansion_remitio, momentum, spike_bool


def indicators(df, vol_n, vol_k, look_back, hold_bars):
    vol_corta, vol_larga, ratio, pico_reciente, expansion_remitio, momentum, spike_bool = _compute(
        df, vol_n, vol_k, look_back
    )

    out = pd.DataFrame(index=df.index)
    out["vol_corta"] = vol_corta
    out["vol_larga"] = vol_larga
    out["ratio_vol"] = ratio
    out["pico_reciente"] = pico_reciente.astype(float)
    out["expansion_remitio"] = expansion_remitio.astype(float)
    out["momentum_confirma"] = momentum.astype(float)
    out["spike_actual"] = spike_bool.astype(float)
    return out


def generate_signals(df, vol_n, vol_k, look_back, hold_bars):
    vol_corta, vol_larga, ratio, pico_reciente, expansion_remitio, momentum, spike_bool = _compute(
        df, vol_n, vol_k, look_back
    )

    entries = (pico_reciente & expansion_remitio & momentum).fillna(False)

    # Salida por tiempo: hold_bars barras después de la entrada
    exit_time = entries.shift(hold_bars, fill_value=False)

    # Salida anticipada: la prima se ha vuelto a abrir (nuevo pico de volatilidad)
    exit_vol = spike_bool.fillna(False)

    exits = (exit_time | exit_vol).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits