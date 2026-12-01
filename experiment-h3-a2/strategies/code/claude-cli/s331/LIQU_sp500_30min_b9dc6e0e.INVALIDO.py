import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_sigma": (1.0, 3.0, "float"),
    "vol_window": (10, 60, "int"),
    "recovery_frac": (0.4, 0.9, "float"),
    "tick_mult": (1.0, 3.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, drop_sigma, vol_window, recovery_frac, tick_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    # Volatilidad y volumen "de contexto": se calculan sobre la ventana
    # ANTERIOR a la barra actual (shift(1)) para que la propia barra de
    # pánico -que es un valor atípico- no infle su propio umbral de
    # comparación. Si se incluyera la barra actual en el cálculo de la
    # desviación estándar, un retorno extremo inflaría la std usada para
    # juzgarlo a sí mismo y la condición de caída casi nunca se cumpliría.
    vol_std = ret.rolling(vol_window).std().shift(1)
    avg_vol = volume.rolling(vol_window).mean().shift(1)

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    volume_ratio = volume / avg_vol

    drop_threshold = -drop_sigma * vol_std

    out = pd.DataFrame(
        {
            "ret": ret,
            "vol_std": vol_std,
            "avg_vol": avg_vol,
            "close_pos": close_pos,
            "volume_ratio": volume_ratio,
            "drop_threshold": drop_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_sigma, vol_window, recovery_frac, tick_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, drop_sigma, vol_window, recovery_frac, tick_mult, hold_max)

    cond_drop = ind["ret"] < ind["drop_threshold"]
    cond_recovery = ind["close_pos"] > recovery_frac
    cond_volume = ind["volume_ratio"] > tick_mult

    raw_signal = (cond_drop & cond_recovery & cond_volume).fillna(False)

    # La señal se confirma con la barra ya cerrada; la entrada ocurre en la
    # apertura de la barra siguiente.
    entries = raw_signal.shift(1).fillna(False)

    # --- Construcción de las salidas ---
    # Nivel de referencia para la toma de prima: el máximo de la barra de
    # entrada, propagado hacia adelante mientras dure la posición.
    entry_high_raw = pd.Series(np.where(entries, high, np.nan), index=df.index)
    entry_high_ffill = entry_high_raw.ffill()

    # Nivel de invalidación: mínimo de la barra de señal (la anterior a la
    # de entrada) menos medio rango de esa misma barra.
    signal_low = low.shift(1)
    signal_range = (high - low).shift(1)
    invalidation_raw = pd.Series(
        np.where(entries, signal_low - 0.5 * signal_range, np.nan), index=df.index
    )
    invalidation_ffill = invalidation_raw.ffill()

    # Contador de barras desde la última entrada, para la salida temporal.
    entry_group = entries.cumsum()
    bars_since_entry = pd.Series(
        np.arange(len(df)), index=df.index
    )
    group_start = bars_since_entry.where(entries).ffill()
    bars_since_entry = (bars_since_entry - group_start).where(entry_group > 0)

    exit_profit = close > entry_high_ffill
    exit_time = bars_since_entry >= hold_max
    exit_invalid = close < invalidation_ffill

    exits = (exit_profit | exit_time.fillna(False) | exit_invalid).fillna(False)
    exits = exits & (entry_group > 0)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits