import pandas as pd
import numpy as np
import math

# Parámetros del espacio de búsqueda (rangos amplios, centrados en los valores sugeridos)
PARAM_SPACE = {
    "gap_atr_mult": (0.25, 2.0, "float"),
    "close_pos_max": (0.1, 0.7, "float"),
    "vol_mult": (0.75, 2.0, "float"),
    "hold_bars": (1, 8, "int"),
    "atr_len": (5, 50, "int"),
}

# Supuesto fijo de estructura de mercado (no es parámetro libre): una sesión regular
# de ~6.5h con barras de 1h tiene 7 barras (ej. 9:30, 10:30, ..., 15:30). Es
# conocimiento de calendario, no un dato derivado del futuro de la serie.
_MAX_BARS_PER_SESSION = 7
_EPS = 1e-12


def _session_bar_number(df):
    # Número de barra dentro de la sesión (0 = primera barra del día), calculado
    # de forma puramente causal con cumcount (solo usa barras ya vistas).
    session_date = df.index.normalize()
    bar_num = session_date.to_series(index=df.index).groupby(session_date).cumcount()
    return bar_num


def indicators(df, gap_atr_mult, close_pos_max, vol_mult, hold_bars, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)  # barra anterior ya cerrada (pasado)

    # ATR causal (media móvil simple del true range, solo barras ya cerradas)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    bar_num = _session_bar_number(df)
    is_first_bar = bar_num == 0
    is_last_bar = bar_num >= (_MAX_BARS_PER_SESSION - 1)

    # Para una barra que es la PRIMERA de su sesión, shift(1) apunta exactamente
    # a la última barra de la sesión anterior (C_prev) y el ATR de esa misma
    # barra (atr.shift(1)) es el ATR "hasta ese cierre". Ambos usan solo pasado.
    c_prev = prev_close
    atr_prev = atr.shift(1)

    gap_threshold = c_prev - gap_atr_mult * atr_prev
    gap_distance = close - gap_threshold  # <0 implica caída suficiente

    close_pos = (close - low) / (high - low + _EPS)

    # Mediana de volumen de "primeras barras" de las últimas 20 sesiones,
    # calculada solo sobre la subsecuencia de primeras barras y desplazada
    # un período (shift(1)) para excluir la sesión actual: 100% causal.
    median_series = pd.Series(np.nan, index=df.index)
    fb_idx = df.index[is_first_bar.fillna(False)]
    if len(fb_idx) > 0:
        fb_vol = volume.loc[fb_idx]
        med = fb_vol.rolling(20, min_periods=5).median().shift(1)
        median_series.loc[fb_idx] = med.values

    volume_ratio = volume / (median_series + _EPS)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_num"] = bar_num.astype(float)
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["gap_threshold"] = gap_threshold
    out["gap_distance"] = gap_distance
    out["close_pos"] = close_pos
    out["median_vol_20_firstbar"] = median_series
    out["volume_ratio"] = volume_ratio
    return out


def generate_signals(df, gap_atr_mult, close_pos_max, vol_mult, hold_bars, atr_len):
    ind = indicators(df, gap_atr_mult, close_pos_max, vol_mult, hold_bars, atr_len)

    is_first_bar = ind["is_first_bar"] >= 0.5
    is_last_bar = ind["is_last_bar"] >= 0.5

    cond_a = ind["gap_distance"] < 0  # close_1 < C_prev - gap_atr_mult*ATR
    cond_b = ind["close_pos"] <= close_pos_max
    cond_c = ind["volume_ratio"] > vol_mult

    setup_ok = (
        is_first_bar
        & cond_a
        & cond_b
        & cond_c
        & ind["atr"].notna()
        & ind["median_vol_20_firstbar"].notna()
    )

    # La señal de entrada se evalúa en la barra ya cerrada (setup_ok) y la
    # orden se dispara en la barra SIGUIENTE (apertura de la 2ª barra de la
    # sesión). shift(1) mira hacia el pasado respecto de la barra actual.
    entry_signal = setup_ok.shift(1).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_signal_arr = entry_signal.to_numpy()
    last_bar_arr = is_last_bar.to_numpy()

    in_position = False
    bars_remaining = 0

    for i in range(n):
        if in_position:
            bars_remaining -= 1
            if bars_remaining <= 0 or last_bar_arr[i]:
                exits[i] = True
                in_position = False
                continue  # no reabrir en la misma barra en que se cierra

        if not in_position and entry_signal_arr[i]:
            entries[i] = True
            in_position = True
            bars_remaining = int(hold_bars)
            # si la propia barra de entrada ya fuese la última de la sesión,
            # se cierra en esa misma barra (seguridad anti-overnight)
            if last_bar_arr[i]:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits