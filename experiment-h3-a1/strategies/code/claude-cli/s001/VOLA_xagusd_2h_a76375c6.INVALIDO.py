import numpy as np
import pandas as pd

# --- Constantes fijas del contrato de la idea (no son parámetros libres) ---
_ATR_BASELINE_LOOKBACK_FIXED = 50   # ventana de mediana de volumen ("últimas 50 barras")

PARAM_SPACE = {
    "atr_period": (20, 80, "int"),     # ventana del ATR, idea de referencia N=50
    "k_spike": (1.5, 4.0, "float"),    # múltiplo del ATR que define "pico de rango"
    "third_frac": (0.2, 0.5, "float"), # fracción del rango que define "tercio inferior"
    "vol_mult": (1.0, 3.0, "float"),   # múltiplo de la mediana de volumen
    "H": (10, 40, "int"),              # barras máximas en posición
}


def _true_range(high, low, close):
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, atr_period, k_spike, third_frac, vol_mult, H):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    tr = _true_range(high, low, close)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Nivel de ATR "antes de la barra actual": evita que el propio pico infle
    # el promedio contra el que se lo compara.
    atr_baseline = atr.shift(1)

    rng = high - low
    range_ratio = rng / atr_baseline

    close_position = (close - low) / rng
    close_position = close_position.replace([np.inf, -np.inf], np.nan)

    vol_median = volume.rolling(
        _ATR_BASELINE_LOOKBACK_FIXED, min_periods=_ATR_BASELINE_LOOKBACK_FIXED
    ).median()
    vol_median_prior = vol_median.shift(1)
    volume_ratio = volume / vol_median_prior

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "atr_baseline": atr_baseline,
            "range_ratio": range_ratio,
            "close_position": close_position,
            "vol_median": vol_median,
            "volume_ratio": volume_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, k_spike, third_frac, vol_mult, H):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, atr_period, k_spike, third_frac, vol_mult, H)
    atr = ind["atr"]
    atr_baseline = ind["atr_baseline"]
    range_ratio = ind["range_ratio"]
    close_position = ind["close_position"]
    volume_ratio = ind["volume_ratio"]

    # Barra de pico: rango extremo + cierre capitulativo (tercio inferior) +
    # volumen anómalo, todo evaluado con datos hasta esa misma barra.
    spike_bar = (
        (range_ratio > k_spike)
        & (close_position <= third_frac)
        & (volume_ratio > vol_mult)
    )
    spike_bar = spike_bar.fillna(False)

    # Confirmación: la barra SIGUIENTE a la de pico cierra por encima del
    # máximo de la barra de pico -> entrada larga en esa barra de confirmación.
    prev_spike = spike_bar.shift(1).fillna(False)
    prev_high = high.shift(1)
    entries = prev_spike & (close > prev_high)
    entries = entries.fillna(False)

    # Valores de la barra de pico que hay que "recordar" mientras dura la
    # posición: su mínimo (stop) y el nivel de ATR previo al pico (objetivo
    # de reversión de volatilidad). Se registran solo en la barra de entrada
    # y se propagan hacia adelante (ffill), lo cual usa únicamente
    # información ya conocida en el pasado, sin mirar al futuro.
    prev_low = low.shift(1)
    prev_atr_baseline = atr_baseline.shift(1)

    recorded_spike_low = pd.Series(np.nan, index=df.index)
    recorded_spike_low[entries] = prev_low[entries]
    recorded_spike_low = recorded_spike_low.ffill()

    recorded_atr_pre = pd.Series(np.nan, index=df.index)
    recorded_atr_pre[entries] = prev_atr_baseline[entries]
    recorded_atr_pre = recorded_atr_pre.ffill()

    # Contador de barras transcurridas desde la última entrada (0 en la
    # propia barra de entrada), usando solo el historial de entradas pasadas.
    entry_id = entries.cumsum()
    bars_since_entry = entries.groupby(entry_id).cumcount()

    exit_vol_normalized = (atr < recorded_atr_pre).fillna(False)
    exit_time = bars_since_entry >= H
    exit_stop = (close < recorded_spike_low).fillna(False)

    exits = exit_vol_normalized | exit_time | exit_stop
    # Antes de la primera entrada no hay posición que cerrar: se anula ahí
    # para no generar señales de salida espurias mientras se está plano.
    exits = exits & (entry_id > 0)
    exits = exits.fillna(False)

    return entries, exits