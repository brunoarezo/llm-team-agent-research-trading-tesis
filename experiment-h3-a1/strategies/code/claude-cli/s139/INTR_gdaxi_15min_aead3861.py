import numpy as np
import pandas as pd

# --- Constantes estructurales del mercado (no son parámetros de la estrategia:
# fijan la subasta de apertura de Fráncfort y el corte de sesión nocturna) ---
APERTURA_HOUR = 9        # hora (local del feed) de apertura del contado / primera vela de sesión
NOCHE_INICIO_HOUR = 22   # hora a partir de la cual empieza a contar la sesión nocturna

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),          # nº de sesiones para el ATR de sesión
    "noche_max": (0.2, 2.0, "float"), # rango_noche / ATR_sesion máximo admitido (noche "comprimida")
    "hold_bars": (2, 10, "int"),      # barras de 15min que se mantiene la posición
}


def _session_features(df, atr_n):
    """
    Calcula, de forma estrictamente causal (solo con datos ya cerrados y
    pasados), las series necesarias:
      - day_mask / night_mask: clasificación horaria de cada barra
      - rango_noche_running: rango (max-min) acumulado de la sesión nocturna
        vigente, congelado (ffill) en cuanto empieza la sesión de contado
      - atr_sesion_bar: ATR calculado con las sesiones (días) COMPLETAS
        anteriores (desfasado una sesión), propagado a todas las barras de
        la sesión en curso.
      - apertura_mask: primera barra de la sesión de contado (la "barra de
        hora_apertura" del enunciado).
    """
    idx = df.index
    hour = idx.hour

    day_mask = pd.Series(
        (hour >= APERTURA_HOUR) & (hour < NOCHE_INICIO_HOUR), index=idx
    )
    night_mask = ~day_mask

    # Etiqueta de sesión: las barras nocturnas de la tarde/noche (>=22h) del
    # dia D-1 pertenecen a la sesion que abre al dia siguiente (D); las
    # barras nocturnas de la madrugada (<9h) del dia D y las barras diurnas
    # del dia D pertenecen todas a la sesion D.
    date_part = pd.Series(idx.normalize(), index=idx)
    evening = pd.Series(hour >= NOCHE_INICIO_HOUR, index=idx)
    session_date = date_part.copy()
    session_date[evening] = date_part[evening] + pd.Timedelta(days=1)

    # --- Rango nocturno, acumulado de forma causal dentro de cada sesión ---
    noche_high_raw = df["high"].where(night_mask)
    noche_low_raw = df["low"].where(night_mask)

    noche_high_running = noche_high_raw.groupby(session_date).transform(
        lambda s: s.cummax().ffill()
    )
    noche_low_running = noche_low_raw.groupby(session_date).transform(
        lambda s: s.cummin().ffill()
    )
    rango_noche_running = noche_high_running - noche_low_running

    # --- ATR de sesion (dia), usando solo sesiones COMPLETAS anteriores ---
    day_high_raw = df["high"].where(day_mask)
    day_low_raw = df["low"].where(day_mask)
    day_close_raw = df["close"].where(day_mask)

    session_day_high = day_high_raw.groupby(session_date).max()
    session_day_low = day_low_raw.groupby(session_date).min()
    session_day_close = day_close_raw.groupby(session_date).last()

    prev_close = session_day_close.shift(1)
    tr1 = session_day_high - session_day_low
    tr2 = (session_day_high - prev_close).abs()
    tr3 = (session_day_low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr_por_sesion = tr.rolling(atr_n, min_periods=1).mean()
    atr_por_sesion_lagged = atr_por_sesion.shift(1)  # excluye la sesion en curso

    atr_sesion_bar = session_date.map(atr_por_sesion_lagged)

    # --- Primera barra de la sesion de contado (barra de hora_apertura) ---
    day_mask_prev = day_mask.shift(1, fill_value=False)
    apertura_mask = day_mask & (~day_mask_prev)

    return day_mask, night_mask, rango_noche_running, atr_sesion_bar, apertura_mask


def indicators(df, atr_n, noche_max, hold_bars):
    _, _, rango_noche_running, atr_sesion_bar, apertura_mask = _session_features(
        df, atr_n
    )

    atr_seguro = atr_sesion_bar.replace(0, np.nan)
    rango_noche_ratio = rango_noche_running / atr_seguro

    mid_apertura = (df["high"] + df["low"]) / 2.0
    margen_umbral = noche_max - rango_noche_ratio  # >0 => noche comprimida

    out = pd.DataFrame(index=df.index)
    out["rango_noche"] = rango_noche_running
    out["atr_sesion"] = atr_sesion_bar
    out["rango_noche_ratio"] = rango_noche_ratio
    out["mid_apertura"] = mid_apertura
    out["margen_umbral"] = margen_umbral
    out["apertura_mask"] = apertura_mask.astype(float)
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, atr_n, noche_max, hold_bars):
    _, _, rango_noche_running, atr_sesion_bar, apertura_mask = _session_features(
        df, atr_n
    )

    atr_seguro = atr_sesion_bar.replace(0, np.nan)
    rango_noche_ratio = rango_noche_running / atr_seguro

    mid_apertura = (df["high"] + df["low"]) / 2.0
    condicion_apertura = (
        apertura_mask
        & (rango_noche_ratio < noche_max)
        & (df["close"] > mid_apertura)
    )

    # La orden se ejecuta en la barra SIGUIENTE al cierre de la barra de
    # apertura (desplazamiento hacia adelante, no usa informacion futura).
    raw_entry = condicion_apertura.shift(1, fill_value=False)
    apertura_low_at_entry = df["low"].shift(1)

    close = df["close"].to_numpy()
    raw_entry_arr = raw_entry.to_numpy()
    apertura_low_arr = apertura_low_at_entry.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    stop_low = np.nan

    for i in range(n):
        if (not in_position) and raw_entry_arr[i]:
            entries[i] = True
            in_position = True
            entry_i = i
            stop_low = apertura_low_arr[i]

        if in_position:
            bars_held = i - entry_i
            cond_stop = (not np.isnan(stop_low)) and (close[i] < stop_low)
            cond_hold = bars_held >= hold_bars
            if cond_stop or cond_hold:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits