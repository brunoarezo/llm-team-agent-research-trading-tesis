import pandas as pd
import numpy as np
import math

# Constantes fijas del modelo (no son parámetros libres de optimización):
# - ventana de referencia para "rango medio" y "volumen medio" recientes
# - ventana de sesión líquida (Londres + EE.UU.) en horas del índice
# - máximo de barras en posición (cierre por tiempo)
_ATR_N = 20
_SESSION_START_HOUR = 6      # 06:00 aprox. apertura de Londres
_SESSION_HOURS = 16          # hasta ~22:00 aprox. cierre de EE.UU.
_HOLD_BARS = 12              # máximo de barras horarias en posición

PARAM_SPACE = {
    "cierre_frac": (0.1, 0.5, "float"),
    "rango_mult": (1.2, 3.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "obj_frac": (0.3, 1.5, "float"),
    "stop_mult": (0.3, 2.0, "float"),
}


def indicators(df, cierre_frac, rango_mult, vol_mult, obj_frac, stop_mult):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Retorno intrabarra y posición del cierre dentro de su propio rango.
    bar_range = (high - low).replace(0.0, np.nan)
    bar_return = close - open_
    close_pos = (close - low) / bar_range

    # Medias de referencia calculadas SOLO con barras anteriores (shift(1)
    # antes del rolling), para que la barra de señal se compare contra su
    # propio pasado y nunca contra sí misma ni contra el futuro.
    avg_range_prior = bar_range.shift(1).rolling(_ATR_N, min_periods=_ATR_N).mean()
    avg_vol_prior = volume.shift(1).rolling(_ATR_N, min_periods=_ATR_N).mean()

    range_ratio = bar_range / avg_range_prior
    vol_ratio = volume / avg_vol_prior

    hour = pd.Series(df.index.hour, index=df.index)
    in_session = (hour >= _SESSION_START_HOUR) & (hour < _SESSION_START_HOUR + _SESSION_HOURS)

    # Firma microestructural de liquidación: barra bajista, cierre pegado
    # al mínimo, rango anómalamente ancho y volumen de tics anómalo, dentro
    # de horas líquidas. Se evalúa con datos de la propia barra t (cerrada).
    signal = (
        (bar_return < 0)
        & (close_pos < cierre_frac)
        & (range_ratio > rango_mult)
        & (vol_ratio > vol_mult)
        & in_session
    )

    # Nivel objetivo y nivel de stop calculados con la barra ANTERIOR
    # (shift(1)): en la fila t representan close_{t-1} y low_{t-1}, es decir
    # los valores de la barra de señal cuando esta fila es la de ejecución
    # (t = señal + 1). Son fórmulas puntuales, sin lookahead.
    target_level = close.shift(1) + obj_frac * bar_range.shift(1)
    stop_level = low.shift(1) - stop_mult * bar_range.shift(1)

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["close_pos"] = close_pos
    out["bar_range"] = bar_range
    out["avg_range_prior"] = avg_range_prior
    out["avg_vol_prior"] = avg_vol_prior
    out["range_ratio"] = range_ratio
    out["vol_ratio"] = vol_ratio
    out["in_session"] = in_session
    out["signal"] = signal
    out["target_level"] = target_level
    out["stop_level"] = stop_level
    return out


def generate_signals(df, cierre_frac, rango_mult, vol_mult, obj_frac, stop_mult):
    ind = indicators(df, cierre_frac, rango_mult, vol_mult, obj_frac, stop_mult)
    n = len(df)

    close = df["close"]
    low = df["low"]

    # La señal se confirma con la barra t ya cerrada; la entrada se ejecuta
    # en la apertura de la barra siguiente t+1 -> desplazar 1 barra hacia
    # adelante usando únicamente información pasada (sin shift negativo).
    entries = ind["signal"].shift(1, fill_value=False)

    # target_level / stop_level en la fila t+1 ya representan los valores
    # de la barra de señal t (por construcción con shift(1) en indicators),
    # así que coinciden exactamente con la fila donde entries es True.
    target_at_entry = ind["target_level"].where(entries)
    stop_at_entry = ind["stop_level"].where(entries)

    # Mantener vigente el objetivo/stop de la última entrada hasta la
    # siguiente (forward-fill: solo propaga información ya conocida).
    target_ff = target_at_entry.ffill()
    stop_ff = stop_at_entry.ffill()

    idx_arr = np.arange(n)
    entry_idx = pd.Series(np.where(entries.values, idx_arr, np.nan), index=df.index).ffill()
    bars_since_entry = pd.Series(idx_arr, index=df.index) - entry_idx

    has_open_ref = entry_idx.notna()
    hit_target = close >= target_ff
    hit_stop = low <= stop_ff
    time_exit = bars_since_entry >= _HOLD_BARS

    exits = has_open_ref & (bars_since_entry >= 1) & (hit_target | hit_stop | time_exit)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool) & (~entries)

    return entries, exits