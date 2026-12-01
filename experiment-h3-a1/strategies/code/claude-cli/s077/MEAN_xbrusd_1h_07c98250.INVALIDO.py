import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "frac_mecha": (0.1, 0.9, "float"),
    "hora_ini": (0, 20, "int"),
}

# Constantes estructurales fijas (no se optimizan, no son la tesis a ajustar):
# ancho de la ventana horaria de solapamiento Londres-Nueva York, y los
# parámetros del stop por ATR / horizonte máximo de la operación.
_SESSION_WIDTH = 5     # horas que dura la ventana de solapamiento
_HOLD_MAX = 24         # barras (horas) máximas en la operación
_STOP_ATR = 1.5        # múltiplo de ATR para el stop
_N_ATR = 14            # barras para el ATR


def _session_mask(index, hora_ini):
    hora_fin = (hora_ini + _SESSION_WIDTH) % 24
    hour = pd.Series(index.hour, index=index)
    if hora_ini < hora_fin:
        return (hour >= hora_ini) & (hour < hora_fin)
    return (hour >= hora_ini) | (hour < hora_fin)


def indicators(df, n_vol, k_sigma, vol_mult, frac_mecha, hora_ini):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    r = np.log(close / close.shift(1))

    # sigma y volumen medio se calculan SOLO con barras previas (shift(1)
    # antes de la ventana rolling): así el propio desplome / pico de volumen
    # de la barra evaluada no infla su propio umbral de comparación, que era
    # lo que impedía disparar la señal en la versión anterior.
    sigma = r.shift(1).rolling(n_vol, min_periods=n_vol).std()
    vol_ma = volume.shift(1).rolling(n_vol, min_periods=n_vol).mean()

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_N_ATR, min_periods=_N_ATR).mean()

    rng = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / rng

    in_session = _session_mask(df.index, hora_ini)

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["sigma"] = sigma
    out["drop_threshold"] = -k_sigma * sigma
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = volume / vol_ma
    out["close_pos_in_range"] = close_pos_in_range
    out["frac_mecha_ref"] = frac_mecha
    out["atr"] = atr
    out["in_session"] = in_session.astype(float)
    return out


def generate_signals(df, n_vol, k_sigma, vol_mult, frac_mecha, hora_ini):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, n_vol, k_sigma, vol_mult, frac_mecha, hora_ini)
    r = ind["r"]
    sigma = ind["sigma"]
    vol_ma = ind["vol_ma"]
    close_pos_in_range = ind["close_pos_in_range"]
    in_session = ind["in_session"].astype(bool)
    atr = ind["atr"]

    # --- Barra de desplome (t), ya cerrada ---
    cond_drop = r < (-k_sigma * sigma)
    cond_vol = volume > (vol_mult * vol_ma)
    cond_session = in_session
    cond_exhaustion = close_pos_in_range >= frac_mecha

    crash_bar = (cond_drop & cond_vol & cond_session & cond_exhaustion).fillna(False)

    # --- Entrada en la barra siguiente (t+1) ---
    entries = crash_bar.shift(1).fillna(False)

    # Nivel objetivo de salida: cierre previo a la barra de desplome,
    # trasladado a la barra de entrada.
    ref_level_at_entry = close.shift(1).shift(1).where(entries)

    # Nivel de stop: mínimo de la barra de desplome menos stop_atr*ATR,
    # trasladado a la barra de entrada (datos ya cerrados en t, sin fuga).
    stop_level_at_entry = (low.shift(1) - _STOP_ATR * atr.shift(1)).where(entries)

    n = len(df)
    idx_arr = np.arange(n)
    entry_positions = np.where(entries.values, idx_arr, -1)
    last_entry_pos = pd.Series(entry_positions, index=df.index).replace(-1, np.nan).ffill()
    bars_since_entry = idx_arr - last_entry_pos.values

    ref_level_ffill = ref_level_at_entry.ffill()
    stop_level_ffill = stop_level_at_entry.ffill()

    has_open_ref = last_entry_pos.notna() & (bars_since_entry <= _HOLD_MAX)

    exit_target = (close >= ref_level_ffill) & has_open_ref
    exit_stop = (close < stop_level_ffill) & has_open_ref
    exit_time = has_open_ref & (bars_since_entry >= _HOLD_MAX)

    exits = (exit_target | exit_stop | exit_time).fillna(False)
    exits = exits & ~entries  # no cerrar en la misma barra en que se abre

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits