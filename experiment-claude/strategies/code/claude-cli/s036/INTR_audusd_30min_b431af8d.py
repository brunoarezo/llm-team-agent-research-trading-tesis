import numpy as np
import pandas as pd

# Horas UTC que delimitan la sesión asiática (estructura de calendario, no
# son hiperparámetros de la estrategia: no cambian la lógica de causalidad).
ASIA_START_HOUR = 22   # apertura Sídney/Tokio
ASIA_END_HOUR = 7      # apertura Londres (primera barra posterior = entrada)

PARAM_SPACE = {
    "k_ext": (0.3, 3.0, "float"),   # umbral de extensión de la sesión asiática, en unidades de ATR%
    "atr_n": (5, 30, "int"),        # nº de barras de 30min para el ATR, calculado ANTES de que abra la ventana
    "hold_bars": (2, 20, "int"),    # nº máximo de barras de 30min en la operación
}


def _session_masks(idx):
    hour = idx.hour
    minute = idx.minute
    is_window_start = (hour == ASIA_START_HOUR) & (minute == 0)
    is_window_end = (hour == (ASIA_END_HOUR - 1) % 24) & (minute == 30)
    is_entry_bar = (hour == ASIA_END_HOUR) & (minute == 0)
    return (
        pd.Series(is_window_start, index=idx),
        pd.Series(is_window_end, index=idx),
        pd.Series(is_entry_bar, index=idx),
    )


def indicators(df, k_ext, atr_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    idx = df.index

    prev_close = close.shift(1)  # causal: solo la barra anterior
    tr = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()  # causal por construcción
    atr_pct = atr / close  # ATR expresado como fracción de precio, causal en cada barra

    is_window_start, is_window_end, is_entry_bar = _session_masks(idx)

    # --- cierre al inicio de la ventana asiática ---
    # Se fija SOLO en la barra de inicio (dato propio de esa barra, no futuro)
    # y se propaga hacia adelante con ffill (operación estrictamente causal:
    # nunca copia un valor desde el futuro, solo lo mantiene desde el pasado).
    cierre_ini_raw = pd.Series(np.nan, index=idx)
    cierre_ini_raw[is_window_start] = close[is_window_start]
    cierre_ini = cierre_ini_raw.ffill()

    # --- cierre de la barra previa al inicio de la ventana (para la salida) ---
    cierre_prev_ini_raw = pd.Series(np.nan, index=idx)
    cierre_prev_ini_raw[is_window_start] = prev_close[is_window_start]
    cierre_prev_ini = cierre_prev_ini_raw.ffill()

    # --- ATR% congelado ANTES de que abra la ventana ---
    # atr_pct.shift(1) en la barra de inicio = ATR calculado con barras que
    # cerraron antes de is_window_start (dato ya disponible en ese instante).
    atr_pct_frozen_raw = pd.Series(np.nan, index=idx)
    atr_pct_frozen_raw[is_window_start] = atr_pct.shift(1)[is_window_start]
    atr_pct_frozen = atr_pct_frozen_raw.ffill()

    # --- cierre de fin de ventana, revelado SOLO a partir de la barra siguiente ---
    # cierre_fin_raw solo tiene valor en la barra que cierra la ventana; al
    # hacer shift(1) ese valor aparece por primera vez una barra después
    # (justo en la barra de entrada), nunca antes: es exactamente lo mismo
    # que "esperar a que la barra cierre" y jamás mira hacia adelante.
    cierre_fin_raw = pd.Series(np.nan, index=idx)
    cierre_fin_raw[is_window_end] = close[is_window_end]
    close_fin_ref = cierre_fin_raw.shift(1)

    # ret_asia solo queda definido (no-NaN) en la barra de entrada, que es la
    # única barra en la que realmente se usa; en el resto de barras es NaN
    # porque en ese instante el retorno de la sesión aún no se conoce.
    ret_asia = close_fin_ref / cierre_ini - 1

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["atr_pct_frozen"] = atr_pct_frozen
    out["cierre_ini"] = cierre_ini
    out["cierre_prev_ini"] = cierre_prev_ini
    out["close_fin_ref"] = close_fin_ref
    out["ret_asia"] = ret_asia
    out["is_window_start"] = is_window_start
    out["is_window_end"] = is_window_end
    out["is_entry_bar"] = is_entry_bar
    return out


def generate_signals(df, k_ext, atr_n, hold_bars):
    ind = indicators(df, k_ext, atr_n, hold_bars)
    n = len(df)

    umbral = -k_ext * ind["atr_pct_frozen"]
    cond_extension = ind["ret_asia"] < umbral
    entries_raw = (ind["is_entry_bar"] & cond_extension).fillna(False).to_numpy()

    close = df["close"].to_numpy()
    cierre_prev_ini = ind["cierre_prev_ini"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    entries_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    ref_level = np.nan

    for i in range(n):
        # 1) gestionar salida de una posición abierta en barras anteriores,
        #    usando solo el cierre de la barra ACTUAL (dato contemporáneo).
        if in_position:
            bars_in_pos += 1
            recovered = (not np.isnan(ref_level)) and (close[i] >= ref_level)
            if recovered or bars_in_pos >= hold_bars:
                exits_arr[i] = True
                in_position = False

        # 2) evaluar entrada en la barra actual (solo puede ser True en la
        #    primera barra posterior al cierre de la ventana asiática).
        if (not in_position) and entries_raw[i]:
            entries_arr[i] = True
            in_position = True
            bars_in_pos = 0
            ref_level = cierre_prev_ini[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits