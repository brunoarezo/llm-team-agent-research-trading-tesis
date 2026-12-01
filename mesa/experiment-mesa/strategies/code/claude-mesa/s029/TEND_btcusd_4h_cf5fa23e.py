import numpy as np
import pandas as pd

PARAM_SPACE = {
    "m": (5, 15, "int"),
    "L": (90, 240, "int"),
    "hold": (10, 30, "int"),
}

_STEP_TOL_ATR = 0.25      # tolerancia del escalon en multiplos de ATR(100)
_BASE_PCTL = 85.0         # percentil del tercio antiguo de L
_STOP_ATR_MULT = 4.0      # stop ancho en multiplos de ATR(100) de entrada
_ATR_PERIOD = 100
_HOLD_HARD_CAP = 48


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _atr(df, period=_ATR_PERIOD):
    tr = _true_range(df)
    return tr.rolling(period, min_periods=period).mean()


def _old_third_pctl85(close, L, k):
    # Ventana de tamanio k+1 (tercio antiguo de L), calculada de forma causal
    # y luego desplazada para quedar alineada con la barra actual t.
    window = k + 1
    rolled = close.rolling(window, min_periods=window).apply(
        lambda x: np.percentile(x, _BASE_PCTL), raw=True
    )
    shift_amount = L - k
    return rolled.shift(shift_amount)


def _broker_hour(df):
    idx = df.index
    if hasattr(idx, "hour"):
        try:
            return pd.Series(idx.hour, index=df.index)
        except Exception:
            pass
    return pd.Series(np.full(len(df), -1), index=df.index)


def _postpone_midnight(signal, is_midnight):
    # Si la senal cae en una barra de 00:00 se posterga al cierre de la
    # siguiente barra (04:00). No se evalua entrada/salida en la barra de
    # medianoche misma.
    sig = signal.copy()
    postponed_mask = sig & is_midnight
    sig = sig & (~is_midnight)
    postponed_next = postponed_mask.shift(1, fill_value=False)
    sig = sig | postponed_next
    return sig


def _compute_components(df, m, L, hold):
    close = df["close"]
    atr100 = _atr(df, _ATR_PERIOD)

    L_eff = max(int(L), 6 * int(m))
    k = L_eff // 3

    median_B2 = close.rolling(m, min_periods=m).median()
    median_B1 = close.shift(m).rolling(m, min_periods=m).median()

    base_pctl85 = _old_third_pctl85(close, L_eff, k)

    step = median_B2 - (median_B1 + _STEP_TOL_ATR * atr100)
    base_gap = close - base_pctl85

    return {
        "close": close,
        "atr100": atr100,
        "median_B1": median_B1,
        "median_B2": median_B2,
        "base_pctl85": base_pctl85,
        "step": step,
        "base_gap": base_gap,
        "L_eff": L_eff,
    }


def indicators(df, m, L, hold):
    c = _compute_components(df, m, L, hold)
    out = pd.DataFrame(index=df.index)
    out["close"] = c["close"]
    out["atr100"] = c["atr100"]
    out["median_B1"] = c["median_B1"]
    out["median_B2"] = c["median_B2"]
    out["base_pctl85"] = c["base_pctl85"]
    out["step"] = c["step"]
    out["base_gap"] = c["base_gap"]
    return out


def generate_signals(df, m, L, hold):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    if n == 0:
        return entries, exits

    c = _compute_components(df, m, L, hold)
    close = c["close"].to_numpy()
    atr100 = c["atr100"].to_numpy()
    step = c["step"].to_numpy()
    base_gap = c["base_gap"].to_numpy()

    hour = _broker_hour(df).to_numpy()
    is_midnight = hour == 0

    cond_a = step > 0
    cond_b = base_gap > 0
    valid = (~np.isnan(step)) & (~np.isnan(base_gap)) & (~np.isnan(atr100))
    raw_entry = cond_a & cond_b & valid

    raw_entry_series = pd.Series(raw_entry, index=df.index)
    is_midnight_series = pd.Series(is_midnight, index=df.index)
    entry_signal = _postpone_midnight(raw_entry_series, is_midnight_series).to_numpy()

    hold_eff = min(int(hold), _HOLD_HARD_CAP)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_idx = -1
    hold_exit_idx = -1
    pending_exit_idx = -1  # salida ya decidida pero postergada por regla de medianoche

    for t in range(n):
        if pending_exit_idx == t:
            exits_arr[t] = True
            in_position = False
            entry_price = np.nan
            entry_atr = np.nan
            entry_idx = -1
            hold_exit_idx = -1
            pending_exit_idx = -1
            continue

        if in_position:
            do_exit = False

            if t >= hold_exit_idx:
                do_exit = True
            elif not np.isnan(entry_atr) and not np.isnan(close[t]):
                stop_level = entry_price - _STOP_ATR_MULT * entry_atr
                if close[t] < stop_level:
                    do_exit = True

            if do_exit:
                if is_midnight[t] and t + 1 < n:
                    pending_exit_idx = t + 1
                else:
                    exits_arr[t] = True
                    in_position = False
                    entry_price = np.nan
                    entry_atr = np.nan
                    entry_idx = -1
                    hold_exit_idx = -1

        if (not in_position) and pending_exit_idx == -1 and entry_signal[t]:
            if not np.isnan(close[t]) and not np.isnan(atr100[t]):
                entries_arr[t] = True
                in_position = True
                entry_price = close[t]
                entry_atr = atr100[t]
                entry_idx = t
                hold_exit_idx = min(t + hold_eff, t + _HOLD_HARD_CAP, n - 1)

    # Si queda una posicion abierta al final de la serie, se fuerza el cierre
    # en la ultima barra disponible para no dejar exits sin su entrada.
    if in_position and not exits_arr[n - 1]:
        exits_arr[n - 1] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits