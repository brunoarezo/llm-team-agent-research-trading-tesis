import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_z": (0.5, 3.0, "float"),
    "atr_period": (5, 30, "int"),
    "hold_bars": (2, 10, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _session_prev_close(df):
    """
    Para cada barra, devuelve el cierre de la ULTIMA barra de la sesion de
    contado europea (aprox. 08:00-16:30 hora local del indice, se aproxima
    aqui con la ultima barra horaria antes de medianoche de cada dia habil,
    ya que solo disponemos de OHLCV) del dia habil ANTERIOR. Solo usa datos
    ya cerrados: para la barra en la fecha D, se usa el ultimo cierre
    disponible de un dia calendario estrictamente anterior a D.
    """
    dates = df.index.normalize()
    # ultimo cierre de cada dia calendario (dato conocido al final de ese dia)
    last_close_per_day = df.groupby(dates)["close"].last()
    # para cada barra, el dia calendario anterior mas reciente con datos
    unique_days = last_close_per_day.index
    # mapear cada fecha de barra al cierre del ultimo dia < fecha_barra
    prev_close_map = last_close_per_day.reindex(unique_days).shift(1)
    prev_close = dates.map(prev_close_map)
    return pd.Series(prev_close, index=df.index)


def _first_bar_of_day_mask(df):
    dates = df.index.normalize()
    return ~dates.duplicated(keep="first")


def indicators(df, gap_z, atr_period, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close_bar = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close_bar).abs(),
            (low - prev_close_bar).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # ATR causal, calculado solo con barras ya cerradas (shift(1) tras la media)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean().shift(1)

    prev_session_close = _session_prev_close(df)
    is_first_bar = _first_bar_of_day_mask(df)

    gap = close - prev_session_close
    gap_atr = gap / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_session_close"] = prev_session_close
    out["gap"] = gap
    out["gap_atr"] = gap_atr
    out["is_first_bar_session"] = is_first_bar.astype(int)
    return out


def generate_signals(df, gap_z, atr_period, hold_bars, stop_atr):
    ind = indicators(df, gap_z, atr_period, hold_bars, stop_atr)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_first_bar = ind["is_first_bar_session"].astype(bool)
    gap_atr = ind["gap_atr"]
    prev_session_close = ind["prev_session_close"]
    atr = ind["atr"]

    entry_condition = (
        is_first_bar
        & gap_atr.notna()
        & (gap_atr < -gap_z)
    )
    entries[entry_condition] = True

    entry_indices = np.flatnonzero(entry_condition.to_numpy())
    close_vals = close.to_numpy()
    prev_close_vals = prev_session_close.to_numpy()
    atr_vals = atr.to_numpy()
    exits_arr = exits.to_numpy()

    for idx in entry_indices:
        entry_price = close_vals[idx]
        target = prev_close_vals[idx]
        atr_at_entry = atr_vals[idx]
        stop_level = entry_price - stop_atr * atr_at_entry if not np.isnan(atr_at_entry) else -np.inf

        max_hold_idx = min(idx + hold_bars, n - 1)
        exit_idx = max_hold_idx

        for j in range(idx + 1, max_hold_idx + 1):
            price_j = close_vals[j]
            if price_j >= target:
                exit_idx = j
                break
            if price_j <= stop_level:
                exit_idx = j
                break

        exits_arr[exit_idx] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits