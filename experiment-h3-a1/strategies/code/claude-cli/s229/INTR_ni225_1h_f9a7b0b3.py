import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),      # dias de historia para normalizar retorno y volumen NY
    "ny_k": (0.3, 2.5, "float"),   # umbral en desviaciones tipicas del retorno de NY
    "vol_q": (0.5, 1.8, "float"),  # multiplo de la mediana de volumen que separa "libro fino" de "desbordado"
    "hold_max": (2, 12, "int"),    # barras maximas en posicion tras la entrada
}

# Horas en hora del broker (CET), usando solo la parte de la hora para no
# depender de si el broker etiqueta las barras en :00 o en :30.
_NY_START_HOUR = 15     # apertura aprox. de Nueva York (barra ~15:xx CET)
_NY_END_HOUR = 22        # cierre de la sesion de Nueva York (barra ~22:xx CET)
_TOKYO_OPEN_HOUR = 1     # primera barra de la sesion de Tokio (01:xx CET / 09:00 JST)
_TOKYO_CLOSE_HOUR = 7    # cierre del contado de Tokio (07:xx CET / 15:00 JST)


def _daily_ny_session_stats(df, vol_n):
    """Para cada fecha de calendario calcula el retorno log de la sesion NY
    (close de la barra ~22h - close de la barra ~15h) y el volumen agregado
    de ese mismo tramo, los normaliza con historia pasada, y devuelve esos
    valores DESPLAZADOS un dia: el valor resultante en la fecha D es el que
    quedo cerrado y disponible al final de la fecha D-1 (la sesion NY de la
    tarde-noche anterior), listo para usarse en la apertura de Tokio de D."""
    idx = df.index
    dates = idx.normalize()

    start_mask = idx.hour == _NY_START_HOUR
    end_mask = idx.hour == _NY_END_HOUR
    session_mask = (idx.hour >= _NY_START_HOUR) & (idx.hour <= _NY_END_HOUR)

    start_close = pd.Series(np.where(start_mask, df["close"].values, np.nan), index=dates)
    end_close = pd.Series(np.where(end_mask, df["close"].values, np.nan), index=dates)
    session_vol = pd.Series(np.where(session_mask, df["volume"].values, np.nan), index=dates)

    start_by_date = start_close.groupby(level=0).max()
    end_by_date = end_close.groupby(level=0).max()
    vol_by_date = session_vol.groupby(level=0).sum(min_count=1)

    daily = pd.DataFrame({"start": start_by_date, "end": end_by_date, "vol": vol_by_date}).sort_index()
    daily["ret_ny"] = np.log(daily["end"]) - np.log(daily["start"])

    min_p = max(3, vol_n // 3)
    ret_std = daily["ret_ny"].rolling(vol_n, min_periods=min_p).std()
    vol_med = daily["vol"].rolling(vol_n, min_periods=min_p).median()

    daily["ret_ny_z"] = daily["ret_ny"] / ret_std
    daily["vol_ratio"] = daily["vol"] / vol_med

    # shift(1): el valor calculado con la sesion de la fila D-1 pasa a
    # etiquetarse en la fila D, que es cuando puede usarse (apertura Tokio D).
    shifted = daily[["ret_ny_z", "vol_ratio"]].shift(1)
    shifted = shifted.rename(columns={"ret_ny_z": "ret_ny_z_next", "vol_ratio": "vol_ratio_next"})
    return shifted


def indicators(df, vol_n, ny_k, vol_q, hold_max):
    idx = df.index
    dates = idx.normalize()

    daily_next = _daily_ny_session_stats(df, vol_n)

    ret_ny_z = pd.Series(daily_next["ret_ny_z_next"].reindex(dates).values, index=idx)
    vol_ratio = pd.Series(daily_next["vol_ratio_next"].reindex(dates).values, index=idx)

    # low de la primera barra de la sesion de Tokio, propagado hacia
    # adelante solo dentro del mismo dia de calendario (nunca hacia atras
    # ni desde dias distintos): sirve de referencia para el stop de salida.
    open_low_raw = pd.Series(np.where(idx.hour == _TOKYO_OPEN_HOUR, df["low"].values, np.nan), index=idx)
    tokyo_open_low = open_low_raw.groupby(dates).ffill()

    out = pd.DataFrame(
        {
            "ret_ny_z": ret_ny_z,
            "vol_ratio": vol_ratio,
            "tokyo_open_low": tokyo_open_low,
        },
        index=idx,
    )
    return out


def generate_signals(df, vol_n, ny_k, vol_q, hold_max):
    ind = indicators(df, vol_n, ny_k, vol_q, hold_max)
    idx = df.index
    n = len(df)

    is_tokyo_open = (idx.hour == _TOKYO_OPEN_HOUR)
    is_tokyo_close = (idx.hour == _TOKYO_CLOSE_HOUR)

    # NY subio significativamente (ret_ny_z > ny_k) con libro fino
    # (vol_ratio < vol_q): el ajuste de cobertura japones sigue pendiente.
    ret_ok = (ind["ret_ny_z"].to_numpy() > ny_k)
    vol_ok = (ind["vol_ratio"].to_numpy() < vol_q)
    long_condition = ret_ok & vol_ok

    entries_arr = np.asarray(is_tokyo_open) & long_condition
    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(False, index=idx)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    tokyo_open_low = ind["tokyo_open_low"].to_numpy()
    is_tokyo_close_arr = np.asarray(is_tokyo_close)

    in_pos = False
    bars_in_pos = 0
    stop_low = np.nan

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            hit_time_exit = is_tokyo_close_arr[i]
            hit_max_hold = bars_in_pos >= hold_max
            hit_stop = (not np.isnan(stop_low)) and (low[i] < stop_low)
            if hit_time_exit or hit_max_hold or hit_stop:
                exits.iloc[i] = True
                in_pos = False
                bars_in_pos = 0
                stop_low = np.nan

        if entries_arr[i] and not in_pos:
            in_pos = True
            bars_in_pos = 0
            stop_low = tokyo_open_low[i]

    return entries, exits