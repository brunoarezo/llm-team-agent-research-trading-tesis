import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "asia_start": (0, 6, "int"),
    "asia_end": (7, 11, "int"),
    "entry_window": (2, 3, "int"),
    "thr": (0.5, 2.5, "float"),
    "hold_bars": (2, 10, "int"),
}


def _session_returns(df, asia_start, asia_end):
    """Para cada barra calcula, si esa barra es el cierre de la sesión
    asiática (hora == asia_end), el retorno asiático (open de asia_start
    a close de la última barra <= asia_end del mismo día). Se devuelve
    alineado con el índice, con NaN fuera de esas barras, usando solo
    datos ya conocidos hasta la barra actual (sin mirar al futuro)."""
    idx = df.index
    hours = idx.hour
    dates = idx.date

    asia_open = pd.Series(np.nan, index=idx)
    asia_close_ret = pd.Series(np.nan, index=idx)

    day_first_open = {}
    for i in range(len(df)):
        d = dates[i]
        h = hours[i]
        if h == asia_start and d not in day_first_open:
            day_first_open[d] = df["open"].iloc[i]
        if h == asia_end and d in day_first_open:
            o = day_first_open[d]
            c = df["close"].iloc[i]
            if o != 0 and not np.isnan(o):
                asia_close_ret.iloc[i] = (c - o) / o

    return asia_close_ret


def _asia_session_high(df, asia_start, asia_end):
    """Máximo de la sesión asiática (desde asia_start hasta asia_end
    inclusive) de cada día, expuesto en la barra de cierre de sesión
    (hora == asia_end) para poder propagarlo hacia adelante sin usar
    información futura."""
    idx = df.index
    hours = idx.hour
    dates = idx.date

    session_high = pd.Series(np.nan, index=idx)
    running_high = {}
    for i in range(len(df)):
        d = dates[i]
        h = hours[i]
        if h == asia_start:
            running_high[d] = df["high"].iloc[i]
        elif d in running_high and asia_start < h <= asia_end:
            running_high[d] = max(running_high[d], df["high"].iloc[i])
        if h == asia_end and d in running_high:
            session_high.iloc[i] = running_high[d]

    return session_high


def indicators(df, asia_start, asia_end, entry_window, thr, hold_bars):
    asia_ret = _session_returns(df, asia_start, asia_end)
    asia_high = _asia_session_high(df, asia_start, asia_end)

    # Propaga hacia adelante (solo pasado -> presente) el último retorno
    # y máximo asiático conocidos, para que estén disponibles en las
    # barras de la ventana europea posteriores al cierre de sesión.
    asia_ret_ffill = asia_ret.ffill()
    asia_high_ffill = asia_high.ffill()

    abs_ret = asia_ret_ffill.abs()
    # Mediana móvil de la magnitud, calculada sobre valores ya conocidos
    # (shift(1) para excluir la observación actual de su propia mediana
    # de referencia y evitar sesgo circular en el umbral).
    median_abs_ret = abs_ret.shift(1).rolling(window=20, min_periods=5).median()

    out = pd.DataFrame(index=df.index)
    out["asia_return"] = asia_ret_ffill
    out["asia_high"] = asia_high_ffill
    out["abs_asia_return"] = abs_ret
    out["median_abs_asia_return"] = median_abs_ret
    out["signal_strength"] = abs_ret / median_abs_ret.replace(0, np.nan)
    return out


def generate_signals(df, asia_start, asia_end, entry_window, thr, hold_bars):
    ind = indicators(df, asia_start, asia_end, entry_window, thr, hold_bars)

    idx = df.index
    hours = idx.hour
    dates = idx.date
    n = len(df)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    # Determina, por día, si la barra de la ventana europea es la PRIMERA
    # barra de esa ventana (hora == asia_end + 1), para disparar la entrada
    # una sola vez por día en lugar de en todas las horas de la ventana.
    entry_hour_start = asia_end + 1
    entry_hour_end = asia_end + entry_window  # inclusive

    active_until = {}  # día -> índice de barra límite de salida
    active_high = {}   # día -> máximo asiático de referencia para salida anticipada

    lookback_ok = ind["median_abs_asia_return"].notna()

    open_position = False
    exit_deadline = None
    exit_high_ref = None

    for i in range(n):
        d = dates[i]
        h = hours[i]

        # --- Lógica de salida para posición abierta ---
        if open_position:
            hit_high = exit_high_ref is not None and df["high"].iloc[i] > exit_high_ref
            if i >= exit_deadline or hit_high:
                exits.iloc[i] = True
                open_position = False
                exit_deadline = None
                exit_high_ref = None

        # --- Lógica de entrada ---
        if not open_position and entry_hour_start <= h <= entry_hour_end and lookback_ok.iloc[i]:
            ret = ind["asia_return"].iloc[i]
            strength = ind["signal_strength"].iloc[i]
            if pd.notna(ret) and pd.notna(strength) and ret < 0 and strength > thr:
                entries.iloc[i] = True
                open_position = True
                exit_deadline = i + hold_bars
                exit_high_ref = ind["asia_high"].iloc[i]

    # Si queda una posición abierta al final de la serie, ciérrala en la
    # última barra disponible para no dejar posiciones colgadas sin señal
    # de salida.
    if open_position:
        exits.iloc[-1] = True

    return entries, exits