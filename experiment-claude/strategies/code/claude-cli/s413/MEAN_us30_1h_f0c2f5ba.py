import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_atr": (0.5, 2.5, "float"),
    "hold_bars": (1, 8, "int"),
    "stop_atr": (1.0, 3.5, "float"),
    "lookback_days": (10, 40, "int"),
}


def _base_series(df, lookback_days):
    """Construye las series intermedias comunes a indicators() y generate_signals()."""
    idx = df.index
    day_labels = pd.Series(idx.date, index=idx)
    is_first_bar = (day_labels != day_labels.shift(1))
    is_first_bar.iloc[0] = True

    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # r1 y rango relativo, solo definidos en la barra de apertura de sesion
    r1_raw = (close - open_) / open_
    rel_range_raw = (high - low) / open_

    r1_first = r1_raw.where(is_first_bar)
    rel_range_first = rel_range_raw.where(is_first_bar)
    close_first = close.where(is_first_bar)
    open_first = open_.where(is_first_bar)
    high_first = high.where(is_first_bar)
    low_first = low.where(is_first_bar)

    # ATR relativo: media movil del rango relativo de las primeras barras de los
    # ultimos `lookback_days` dias habiles. Se calcula solo sobre la subserie de
    # primeras barras (sin mirar al futuro: rolling estandar, no centrado) y
    # luego se propaga hacia adelante (ffill) para que este disponible durante
    # el resto del dia, incluida la barra de entrada.
    rel_range_only_first = rel_range_first.dropna()
    atr_rel_on_first = rel_range_only_first.rolling(
        lookback_days, min_periods=max(3, lookback_days // 2)
    ).mean()
    atr_rel_full = atr_rel_on_first.reindex(df.index).ffill()

    # posicion del cierre de la primera barra dentro de su propio rango
    range_first = (high_first - low_first)
    pos_in_range = (close_first - low_first) / range_first.replace(0, np.nan)

    # valor de apertura de la primera barra del dia, propagado al resto de la sesion
    open_first_ffill = open_first.ffill()

    # hora fija de la primera barra (horario de sesion conocido de antemano,
    # no se infiere de precios futuros) -> hora de la ultima barra del dia
    first_hours = idx[is_first_bar.values].hour
    first_bar_hour = int(pd.Series(first_hours).mode().iloc[0]) if len(first_hours) else int(idx.hour[0])
    last_bar_hour = (first_bar_hour - 1) % 24
    is_last_bar = pd.Series(idx.hour == last_bar_hour, index=idx)

    return {
        "is_first_bar": is_first_bar,
        "r1_first": r1_first,
        "atr_rel_full": atr_rel_full,
        "pos_in_range": pos_in_range,
        "open_first_ffill": open_first_ffill,
        "is_last_bar": is_last_bar,
    }


def indicators(df, umbral_atr, hold_bars, stop_atr, lookback_days):
    base = _base_series(df, lookback_days)

    r1_first = base["r1_first"]
    atr_rel_full = base["atr_rel_full"]
    pos_in_range = base["pos_in_range"]
    open_first_ffill = base["open_first_ffill"]
    is_first_bar = base["is_first_bar"]

    threshold = umbral_atr * atr_rel_full.where(is_first_bar)

    out = pd.DataFrame(index=df.index)
    out["r1_first"] = r1_first
    out["atr_rel"] = atr_rel_full
    out["threshold"] = threshold
    out["pos_in_range_first"] = pos_in_range
    out["open_first"] = open_first_ffill
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_last_bar"] = base["is_last_bar"].astype(float)
    return out


def generate_signals(df, umbral_atr, hold_bars, stop_atr, lookback_days):
    base = _base_series(df, lookback_days)

    is_first_bar = base["is_first_bar"]
    r1_first = base["r1_first"]
    atr_rel_full = base["atr_rel_full"]
    pos_in_range = base["pos_in_range"]
    open_first_ffill = base["open_first_ffill"]
    is_last_bar = base["is_last_bar"]

    atr_rel_at_first = atr_rel_full.where(is_first_bar)

    cond_a = r1_first < 0
    cond_b = r1_first.abs() > (umbral_atr * atr_rel_at_first)
    cond_c = pos_in_range < (1.0 / 3.0)

    signal_first = (cond_a & cond_b & cond_c).fillna(False)

    # la señal, calculada con la primera barra ya cerrada, dispara la entrada
    # en la apertura de la barra SIGUIENTE (shift hacia adelante en el tiempo,
    # es decir shift(1), que solo usa informacion pasada)
    entry_signal = signal_first.shift(1).fillna(False)

    n = len(df)
    open_ = df["open"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    entry_signal_arr = entry_signal.to_numpy()
    atr_rel_arr = atr_rel_full.to_numpy(dtype=float)
    open_first_arr = open_first_ffill.to_numpy(dtype=float)
    is_last_bar_arr = is_last_bar.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    stop_price = -np.inf
    target_price = np.inf

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            if not np.isnan(low[i]) and low[i] <= stop_price:
                exit_now = True
            elif not np.isnan(high[i]) and high[i] >= target_price:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True
            elif is_last_bar_arr[i]:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                stop_price = -np.inf
                target_price = np.inf
        else:
            if entry_signal_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
                entry_price = open_[i]
                atr_rel_val = atr_rel_arr[i]
                if np.isnan(atr_rel_val):
                    stop_price = -np.inf
                else:
                    atr_abs = atr_rel_val * entry_price
                    stop_price = entry_price - stop_atr * atr_abs
                target_price = open_first_arr[i] if not np.isnan(open_first_arr[i]) else np.inf

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits