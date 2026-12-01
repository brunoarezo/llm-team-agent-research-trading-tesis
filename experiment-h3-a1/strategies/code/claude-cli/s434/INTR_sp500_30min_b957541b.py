import numpy as np
import pandas as pd

# --- Constantes de sesión (horario de EE.UU., bars de 30min) ---
SESSION_OPEN_MIN = 9 * 60 + 30   # 09:30
SESSION_CLOSE_MIN = 16 * 60      # 16:00
BAR_MINUTES = 30

PARAM_SPACE = {
    "open_thr": (0.1, 1.5, "float"),
    "vol_window": (10, 80, "int"),
    "entry_offset": (1, 5, "int"),
    "hold_bars": (1, 6, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def _minutes_of_day(idx):
    return idx.hour * 60 + idx.minute


def _session_dates(df):
    # Clave de agrupación por día de sesión (solo usa la fecha propia de cada barra)
    return df.index.normalize()


def _open_bar_return_ffill(df, dates):
    """Calcula el retorno de la barra de apertura de la sesión y lo propaga
    hacia adelante dentro del mismo día (ffill, nunca bfill)."""
    grp = df.groupby(dates)
    is_open_bar = grp.cumcount() == 0

    raw_ret = df["close"] / df["open"] - 1.0
    r_open_series = pd.Series(np.nan, index=df.index)
    r_open_series[is_open_bar] = raw_ret[is_open_bar]

    # Propagación causal: solo usa el valor ya conocido de la propia barra
    # de apertura (pasado), nunca información futura.
    r_open_ffill = r_open_series.groupby(dates).ffill()
    return r_open_ffill, is_open_bar, r_open_series


def _vol_of_open_returns(r_open_series, dates, vol_window):
    """Desvío estándar móvil calculado SOLO sobre la subserie de retornos
    de apertura (uno por día), propagado luego al resto del día con ffill."""
    open_vals = r_open_series.dropna()
    vol_on_open_bars = open_vals.rolling(vol_window, min_periods=max(5, vol_window // 2)).std()

    vol_series = pd.Series(np.nan, index=r_open_series.index)
    vol_series.loc[vol_on_open_bars.index] = vol_on_open_bars.values
    vol_ffill = vol_series.groupby(dates).ffill()
    return vol_ffill


def indicators(df, open_thr, vol_window, entry_offset, hold_bars, stop_atr):
    dates = _session_dates(df)
    minutes = pd.Series(_minutes_of_day(df.index), index=df.index)

    r_open_ffill, is_open_bar, r_open_raw = _open_bar_return_ffill(df, dates)
    vol_open_ffill = _vol_of_open_returns(r_open_raw, dates, vol_window)

    r_open_norm = r_open_ffill / vol_open_ffill.replace(0.0, np.nan)

    # Rango medio de las últimas 20 barras (solo pasado, rolling simple sin center)
    atr20 = (df["high"] - df["low"]).rolling(20, min_periods=10).mean()

    target_entry_min = SESSION_CLOSE_MIN - entry_offset * BAR_MINUTES
    dist_to_entry_bar = (minutes - target_entry_min).abs()

    margin_to_threshold = r_open_norm - open_thr
    stop_distance = stop_atr * atr20

    out = pd.DataFrame(
        {
            "minutes_of_day": minutes.astype(float),
            "r_open": r_open_ffill,
            "vol_open": vol_open_ffill,
            "r_open_norm": r_open_norm,
            "margin_to_threshold": margin_to_threshold,
            "atr20": atr20,
            "stop_distance": stop_distance,
            "dist_to_entry_bar": dist_to_entry_bar.astype(float),
            "is_open_bar": is_open_bar.astype(float),
            "hold_bars_param": float(hold_bars),
        },
        index=df.index,
    )
    return out


def generate_signals(df, open_thr, vol_window, entry_offset, hold_bars, stop_atr):
    dates = _session_dates(df)
    minutes = pd.Series(_minutes_of_day(df.index), index=df.index)

    r_open_ffill, is_open_bar, r_open_raw = _open_bar_return_ffill(df, dates)
    vol_open_ffill = _vol_of_open_returns(r_open_raw, dates, vol_window)
    r_open_norm = r_open_ffill / vol_open_ffill.replace(0.0, np.nan)

    atr20 = (df["high"] - df["low"]).rolling(20, min_periods=10).mean()

    target_entry_min = SESSION_CLOSE_MIN - entry_offset * BAR_MINUTES

    is_entry_bar = (minutes == target_entry_min)
    # No se entra si la sesión está incompleta: exige que ya exista el
    # retorno de apertura (ya ocurrido, es decir, dato pasado) y que la
    # propia barra de apertura esté antes del target (orden temporal lógico).
    has_open_info = r_open_norm.notna() & (target_entry_min > SESSION_OPEN_MIN)

    entries = is_entry_bar & has_open_info & (r_open_norm > open_thr)
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].to_numpy()
    low_vals = df["low"].to_numpy()
    atr_vals = atr20.to_numpy()
    minutes_vals = minutes.to_numpy()
    dates_vals = dates.to_numpy()
    n = len(df)

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        entry_close = close_vals[pos]
        entry_atr = atr_vals[pos]
        has_stop = not np.isnan(entry_atr)
        stop_price = entry_close - stop_atr * entry_atr if has_stop else -np.inf
        entry_date = dates_vals[pos]

        exit_pos = None
        bars_held = 0
        j = pos + 1
        while j < n and dates_vals[j] == entry_date:
            bars_held += 1
            # 1) cierre de la sesión americana
            if minutes_vals[j] >= SESSION_CLOSE_MIN:
                exit_pos = j
                break
            # 2) stop por recorrido adverso
            if has_stop and low_vals[j] <= stop_price:
                exit_pos = j
                break
            # 3) límite de barras mantenidas
            if bars_held >= hold_bars:
                exit_pos = j
                break
            j += 1

        if exit_pos is None:
            # Si no se encontró barra de cierre explícita (fin de datos),
            # se cierra en la última barra disponible de esa misma sesión.
            k = pos + 1
            last_same_day = pos
            while k < n and dates_vals[k] == entry_date:
                last_same_day = k
                k += 1
            exit_pos = last_same_day if last_same_day > pos else None

        if exit_pos is not None:
            exits.iloc[exit_pos] = True

    return entries, exits