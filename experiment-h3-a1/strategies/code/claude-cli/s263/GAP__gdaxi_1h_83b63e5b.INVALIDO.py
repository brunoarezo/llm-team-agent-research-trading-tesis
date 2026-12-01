import pandas as pd
import numpy as np

# Periodo fijo para el ATR en log-espacio. No es un parámetro libre porque
# el valor clásico de Wilder (14) es un estándar robusto y no forma parte
# de la tesis (la tesis está en el umbral del hueco, la recuperación intrabarra,
# el filtro de tendencia, la duración de la operación y el stop).
_ATR_N = 14
# Hora de apertura de la sesión de efectivo de Fráncfort (CET). Es un hecho
# del calendario bursátil, no un parámetro a optimizar.
_OPEN_HOUR = 9

PARAM_SPACE = {
    "g_in": (0.5, 3.0, "float"),        # umbral del hueco bajista, en unidades de ATR log
    "rec_frac": (0.1, 0.9, "float"),    # fracción de rango recuperada dentro de la barra de apertura
    "n_tend": (20, 150, "int"),         # ventana de la SMA de régimen (barras de 1h)
    "hold_bars": (1, 10, "int"),        # barras de permanencia tras la entrada
    "stop_atr": (0.5, 4.0, "float"),    # stop en múltiplos de ATR log por debajo del precio de entrada
}


def _core(df, n_tend):
    """Componentes continuos comunes a indicators() y generate_signals()."""
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    log_close = np.log(close)
    log_open = np.log(open_)
    log_high = np.log(high)
    log_low = np.log(low)
    prev_log_close = log_close.shift(1)

    # Hueco entre el cierre de la sesión previa y la apertura de la barra actual.
    gap = log_open - prev_log_close

    # True range en log-espacio, usando solo datos de la barra actual y la anterior.
    tr = pd.concat(
        [
            log_high - log_low,
            (log_high - prev_log_close).abs(),
            (log_low - prev_log_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado con barras estrictamente anteriores a la barra del hueco,
    # para no mezclar la propia volatilidad del hueco en su normalizador.
    atr_log = tr.rolling(_ATR_N).mean()
    atr_norm = atr_log.shift(1)

    gap_z = gap / atr_norm

    bar_range = (high - low).replace(0.0, np.nan)
    recovery = (close - low) / bar_range

    sma_tend = close.rolling(n_tend).mean()

    session_open = pd.Series(
        (df.index.hour == _OPEN_HOUR).astype(float), index=df.index
    )

    return gap, atr_norm, gap_z, recovery, sma_tend, session_open


def indicators(df, g_in, rec_frac, n_tend, hold_bars, stop_atr):
    close = df["close"]
    gap, atr_norm, gap_z, recovery, sma_tend, session_open = _core(df, n_tend)

    # Nivel de stop hipotético si se entrara en el cierre de cada barra,
    # expuesto de forma continua (no solo en las barras de entrada real).
    stop_level = close * np.exp(-stop_atr * atr_norm)

    out = pd.DataFrame(
        {
            "gap": gap,
            "atr_norm": atr_norm,
            "gap_z": gap_z,
            "recovery": recovery,
            "sma_tend": sma_tend,
            "session_open": session_open,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    # g_in, rec_frac y hold_bars no generan columnas propias adicionales:
    # se usan para construir las señales discretas en generate_signals().
    return out


def generate_signals(df, g_in, rec_frac, n_tend, hold_bars, stop_atr):
    close = df["close"]
    low = df["low"]

    gap, atr_norm, gap_z, recovery, sma_tend, session_open = _core(df, n_tend)

    raw_entry = (
        (session_open > 0.5)
        & (gap_z < -g_in)
        & (recovery >= rec_frac)
        & (close > sma_tend)
    )
    raw_entry = raw_entry.fillna(False)

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    atr_vals = atr_norm.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    stop_level = np.nan

    for t in range(n):
        if in_position:
            bars_since = t - entry_idx
            if low_vals[t] <= stop_level:
                exits_arr[t] = True
                in_position = False
                continue
            if bars_since >= hold_bars:
                exits_arr[t] = True
                in_position = False
                continue
        else:
            if raw_entry_vals[t] and not np.isnan(atr_vals[t]):
                entries_arr[t] = True
                in_position = True
                entry_idx = t
                stop_level = close_vals[t] * np.exp(-stop_atr * atr_vals[t])

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits