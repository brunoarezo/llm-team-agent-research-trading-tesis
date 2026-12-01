import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (0, 6, "int"),
    "dur_horas": (2, 6, "int"),
    "k": (1.0, 3.5, "float"),
    "hold_bars": (4, 24, "int"),
    "lookback_ret": (100, 300, "int"),
}


def _session_window_id(index, hora_ini, dur_horas):
    """Identifica cada ventana de baja liquidez con un id único (fecha + ventana)."""
    hour = index.hour
    hora_fin = (hora_ini + dur_horas) % 24
    if hora_fin > hora_ini:
        in_window = (hour >= hora_ini) & (hour < hora_fin)
    else:
        # ventana que cruza medianoche
        in_window = (hour >= hora_ini) | (hour < hora_fin)

    # día de sesión: si la ventana cruza medianoche, las barras después de las 0h
    # pertenecen a la sesión que empezó el día anterior
    session_date = pd.Series(index.date, index=index)
    if hora_fin <= hora_ini:
        before_start = hour < hora_ini
        session_date = session_date.where(~before_start, session_date - pd.Timedelta(days=1))

    window_id = session_date.astype(str) + "_" + session_date.astype(str)
    window_id = window_id.where(in_window, other=np.nan)
    return pd.Series(in_window, index=index), pd.Series(session_date, index=index)


def indicators(df, hora_ini, dur_horas, k, hold_bars, lookback_ret):
    idx = df.index
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(lookback_ret, min_periods=lookback_ret).std()
    ret_zscore = ret / ret_std.replace(0, np.nan)

    in_window, session_date = _session_window_id(idx, hora_ini, dur_horas)

    hour_of_day = pd.Series(idx.hour, index=idx)
    # mediana de volumen de esa misma hora del día en las últimas 20 sesiones (días distintos)
    vol_by_hour = pd.DataFrame({"vol": volume, "hour": hour_of_day, "date": pd.Series(idx.date, index=idx)})
    # para cada hora, construir la serie de volumen agrupada por día y calcular
    # la mediana móvil de las últimas 20 observaciones de esa hora (sin la barra actual)
    vol_median_hour = pd.Series(index=idx, dtype=float)
    for h, sub in vol_by_hour.groupby("hour"):
        sub_sorted = sub.sort_index()
        med = sub_sorted["vol"].shift(1).rolling(20, min_periods=5).median()
        vol_median_hour.loc[sub_sorted.index] = med.values

    # VWAP acumulado desde el inicio de cada ventana de baja liquidez
    typical_price = close
    tp_vol = typical_price * volume
    window_key = session_date.astype(str) + "|" + in_window.astype(str)
    # solo relevante dentro de la ventana; se agrupa por (fecha_sesion) y se
    # resetea el acumulado fuera de la ventana usando where
    tp_vol_in = tp_vol.where(in_window, 0.0)
    vol_in = volume.where(in_window, 0.0)

    grp = session_date.astype(str)
    cum_tp_vol = tp_vol_in.groupby(grp).cumsum()
    cum_vol = vol_in.groupby(grp).cumsum()
    vwap_window = cum_tp_vol / cum_vol.replace(0, np.nan)
    # fuera de la ventana no tiene sentido, se deja como NaN (ffill dentro de la sesión ya cubierto por cumsum)
    vwap_window = vwap_window.where(in_window, np.nan)

    out = pd.DataFrame(index=idx)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["ret_zscore"] = ret_zscore
    out["vol_median_hour"] = vol_median_hour
    out["volume"] = volume
    out["in_window"] = in_window
    out["vwap_window"] = vwap_window
    out["hour"] = hour_of_day
    out["session_date_str"] = grp
    return out


def generate_signals(df, hora_ini, dur_horas, k, hold_bars, lookback_ret):
    ind = indicators(df, hora_ini, dur_horas, k, hold_bars, lookback_ret)
    close = df["close"]
    idx = df.index

    in_window = ind["in_window"].fillna(False)
    ret_zscore = ind["ret_zscore"]
    vol_median_hour = ind["vol_median_hour"]
    volume = ind["volume"]
    vwap_window = ind["vwap_window"]
    hour = ind["hour"]

    entry_cond = (
        in_window
        & (ret_zscore < -k)
        & (volume > vol_median_hour)
        & ret_zscore.notna()
        & vol_median_hour.notna()
    )

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    hora_fin = (hora_ini + dur_horas) % 24
    end_of_window = (hour == hora_fin)

    in_position = False
    entry_pos = -1

    entry_cond_arr = entry_cond.values
    close_arr = close.values
    vwap_arr = vwap_window.values
    end_window_arr = end_of_window.values
    in_window_arr = in_window.values

    entries_arr = np.zeros(len(idx), dtype=bool)
    exits_arr = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not in_position:
            if entry_cond_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_pos = i
        else:
            bars_held = i - entry_pos
            vwap_val = vwap_arr[i]
            hit_vwap = (not np.isnan(vwap_val)) and (close_arr[i] > vwap_val)
            window_over = end_window_arr[i] or (not in_window_arr[i])
            max_hold = bars_held >= hold_bars
            if hit_vwap or window_over or max_hold:
                exits_arr[i] = True
                in_position = False
                entry_pos = -1

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits