import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 50, "int"),
    "v_min": (0.3, 0.8, "float"),
}

# Constantes fijas por diseño (no son ejes de optimización):
_HYST = 0.14        # histeresis de salida/rearme: v_min - _HYST
_HOLD_MAX = 24       # tenencia maxima fija (4 dias en 4h)


def indicators(df, n, v_min):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    diff = close.diff()
    ascending = (diff > 0).astype(float)
    ascending.iloc[0] = 0.0

    bar_range = (high - low)

    num = (bar_range * ascending).rolling(window=n, min_periods=n).sum()
    den = bar_range.rolling(window=n, min_periods=n).sum()

    V = num / den.replace(0.0, np.nan)

    idx_pos = np.arange(len(df))
    valid_mask = idx_pos >= n  # equivale a t >= n+1 en 1-indexado
    V = V.where(valid_mask)

    roll_high = high.rolling(window=n, min_periods=n).max()
    roll_low = low.rolling(window=n, min_periods=n).min()
    mid = ((roll_high + roll_low) / 2.0).where(valid_mask)

    exit_level = pd.Series(v_min - _HYST, index=df.index)

    return pd.DataFrame({
        "V": V,
        "mid": mid,
        "exit_level": exit_level,
    })


def generate_signals(df, n, v_min):
    close = df["close"]
    n_bars = len(df)

    ind = indicators(df, n, v_min)
    V = ind["V"]
    mid = ind["mid"]

    exit_thresh = v_min - _HYST

    # --- Cruce al alza y filtro de estado de precio (vectorizados, solo pasado) ---
    V_prev = V.shift(1)
    cross_up = (V_prev <= v_min) & (V > v_min)
    cross_up = cross_up.fillna(False)

    price_filter = (close > mid).fillna(False)

    V_arr = V.to_numpy()
    cross_arr = cross_up.to_numpy()
    price_arr = price_filter.to_numpy()

    # --- Rearme basado solo en los datos (pasada secuencial, sin mirar al futuro) ---
    last_cross = -1
    dip_since_cross = True  # True = condicion de rearme satisfecha (caso inicial: sin cruce previo)

    raw_signal = np.zeros(n_bars, dtype=bool)

    for t in range(n_bars):
        # incorporar la barra r = t-1 como posible dip, si es posterior al ultimo cruce
        r = t - 1
        if r >= 0 and r > last_cross:
            v_r = V_arr[r]
            if not np.isnan(v_r) and v_r <= exit_thresh:
                dip_since_cross = True

        rearm_ok = dip_since_cross

        if cross_arr[t] and price_arr[t] and rearm_ok:
            raw_signal[t] = True

        if cross_arr[t]:
            last_cross = t
            dip_since_cross = False  # se exige un nuevo dip estrictamente posterior a este cruce

    # --- Identificacion de barras no operables (00:00 del broker) ---
    try:
        is_midnight = (df.index.hour == 0)
    except AttributeError:
        is_midnight = np.zeros(n_bars, dtype=bool)
    is_midnight = np.asarray(is_midnight, dtype=bool)

    def _next_operable(idx):
        nxt = idx + 1
        if nxt < n_bars and is_midnight[nxt]:
            nxt += 1
        if nxt >= n_bars:
            return None
        return nxt

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    position_open = False
    entry_bar_idx = None
    pending_entry_target = None
    pending_exit_target = None

    for t in range(n_bars):
        # 1. Ejecutar salida pendiente
        if pending_exit_target == t:
            exits[t] = True
            position_open = False
            entry_bar_idx = None
            pending_exit_target = None

        # 2. Ejecutar entrada pendiente (con clausula de cancelacion)
        if pending_entry_target == t:
            v_prev_exec = V_arr[t - 1] if t - 1 >= 0 else np.nan
            cancel = (not np.isnan(v_prev_exec)) and (v_prev_exec < exit_thresh)
            if (not cancel) and (not position_open):
                entries[t] = True
                position_open = True
                entry_bar_idx = t
            pending_entry_target = None

        # 3. Evaluar condicion de salida sobre posicion abierta (cierre de la barra t)
        if position_open and pending_exit_target is None:
            bars_held = t - entry_bar_idx
            v_now = V_arr[t]
            exit_cond = ((not np.isnan(v_now)) and (v_now < exit_thresh)) or (bars_held >= _HOLD_MAX)
            if exit_cond:
                target = _next_operable(t)
                if target is not None:
                    pending_exit_target = target

        # 4. Evaluar nueva senal de entrada (solo si no hay posicion ni entrada pendiente)
        if (not position_open) and pending_entry_target is None:
            if raw_signal[t]:
                target = _next_operable(t)
                if target is not None:
                    pending_entry_target = target

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits