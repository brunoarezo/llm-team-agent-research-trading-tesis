import pandas as pd
import numpy as np
import math

# Parametros libres: los 4 controlan la señal de entrada (filtro de fuerza del
# cierre y filtro de regimen de rango). La salida es puramente temporal
# (primera barra tras la reapertura), por lo que no necesita parametros propios.
PARAM_SPACE = {
    "n_barras_sesion": (3, 25, "int"),     # barras usadas para medir el rango reciente del cierre
    "cierre_pct_min": (0.05, 0.75, "float"),  # percentil minimo del cierre dentro de ese rango
    "atr_n": (3, 20, "int"),               # barras para el rango verdadero medio (ATR corto)
    "atr_mult": (1.0, 3.0, "float"),       # multiplicador maximo sobre la mediana de referencia del ATR
}

# Barras por dia de sesion asumidas para ni225 en timeframe 1h (dos bloques
# horarios con pausa de mediodia, ~5 barras/dia). Es una constante fija de
# calendario/estructura del instrumento, no se deriva de precios ni de
# informacion futura: solo fija el tamano de la ventana de referencia del ATR.
_BARS_PER_DAY_ASSUMED = 5
_ATR_BASELINE_DAYS = 60


def indicators(df, n_barras_sesion, cierre_pct_min, atr_n, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # --- Rango verdadero y su media movil corta (causal: usa cierre previo) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Referencia de "regimen normal" de rango: mediana movil larga del ATR.
    baseline_window = _ATR_BASELINE_DAYS * _BARS_PER_DAY_ASSUMED
    atr_baseline = atr.rolling(
        window=baseline_window, min_periods=max(atr_n, baseline_window // 4)
    ).median()
    atr_ratio = atr / atr_baseline.replace(0, np.nan)

    # --- Posicion del cierre dentro del rango de las ultimas n barras (causal) ---
    roll_min = low.rolling(window=n_barras_sesion, min_periods=n_barras_sesion).min()
    roll_max = high.rolling(window=n_barras_sesion, min_periods=n_barras_sesion).max()
    rng = (roll_max - roll_min).replace(0, np.nan)
    close_pos = (close - roll_min) / rng

    # --- Marcadores de sesion a partir de la hora del indice (metadato de
    # calendario, no de precio). Se calculan de forma expansiva (solo con
    # informacion hasta la barra actual) para no mirar horas futuras: la hora
    # de cierre/apertura de sesion se "descubre" la primera vez que aparece y
    # a partir de ahi cualquier barra que iguale ese extremo horario queda
    # marcada como cierre/apertura de sesion. ---
    hour = pd.Series(df.index.hour, index=df.index).astype(float)
    running_max_hour = hour.expanding().max()
    running_min_hour = hour.expanding().min()
    is_session_end = (hour == running_max_hour).astype(float)
    is_session_start = (hour == running_min_hour).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_baseline"] = atr_baseline
    out["atr_ratio"] = atr_ratio
    out["close_pos"] = close_pos
    out["is_session_end"] = is_session_end
    out["is_session_start"] = is_session_start
    return out


def generate_signals(df, n_barras_sesion, cierre_pct_min, atr_n, atr_mult):
    ind = indicators(df, n_barras_sesion, cierre_pct_min, atr_n, atr_mult)

    valid = ind["close_pos"].notna() & ind["atr_ratio"].notna()
    is_session_end = ind["is_session_end"] > 0.5
    is_session_start = ind["is_session_start"] > 0.5

    # Filtro de fuerza previa: el cierre de la sesion que termina no quedo en
    # el extremo inferior de su propio rango reciente (evita cerrar en panico).
    strong_close = ind["close_pos"] > cierre_pct_min

    # Filtro de regimen: evita entrar cuando el rango ya esta anormalmente
    # ensanchado (riesgo de hueco de cola en vez de prima ordinaria).
    normal_range = ind["atr_ratio"] <= atr_mult

    entries = is_session_end & strong_close & normal_range & valid
    entries = entries.fillna(False)

    # Salida puramente temporal: la primera barra tras la reapertura
    # (marcador de inicio de sesion), sin condicion de precio.
    exits = is_session_start.fillna(False)

    return entries, exits