import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 20, "int"),
    "hora_salida": (14, 23, "int"),
    "umbral_ret": (-0.02, 0.02, "float"),
    "hold_bars": (2, 12, "int"),
}


def _week_start_return(df):
    """Retorno acumulado de la semana en curso, medido desde el close del
    jueves de la semana anterior (dato ya materializado, sin usar futuro)."""
    idx = df.index
    dow = idx.dayofweek  # lunes=0 ... domingo=6
    iso_year = idx.isocalendar().year.to_numpy()
    iso_week = idx.isocalendar().week.to_numpy()
    week_key = iso_year.astype(np.int64) * 100 + iso_week.astype(np.int64)

    close = df["close"].to_numpy()
    n = len(df)

    # Cierre de referencia = último close del jueves (dow==3) visto hasta el momento,
    # actualizado únicamente cuando cambia la semana (así queda fijo el jueves
    # de la semana anterior mientras dure la semana actual).
    ref_close = np.full(n, np.nan)
    last_thursday_close = np.nan
    pending_ref = np.nan
    current_week = None

    for i in range(n):
        wk = week_key[i]
        if current_week is None or wk != current_week:
            # nueva semana: el ref para esta semana es el último jueves cerrado
            # que se había capturado (de la semana anterior)
            pending_ref = last_thursday_close
            current_week = wk
        ref_close[i] = pending_ref
        if dow[i] == 3:  # jueves: actualizar referencia para próximas semanas
            last_thursday_close = close[i]

    ref_close = pd.Series(ref_close, index=idx)
    week_ret = (df["close"] - ref_close) / ref_close
    return week_ret


def indicators(df, hora_entrada, hora_salida, umbral_ret, hold_bars):
    week_ret = _week_start_return(df)
    is_friday = pd.Series(df.index.dayofweek == 4, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["week_return"] = week_ret
    out["is_friday"] = is_friday.astype(float)
    out["hour"] = hour.astype(float)
    out["hedge_condition"] = (week_ret < umbral_ret).astype(float)
    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_ret, hold_bars):
    ind = indicators(df, hora_entrada, hora_salida, umbral_ret, hold_bars)

    week_ret = ind["week_return"]
    hour = df.index.hour
    dow = df.index.dayofweek

    is_friday = pd.Series(dow == 4, index=df.index)
    at_entry_hour = pd.Series(hour == hora_entrada, index=df.index)
    at_exit_hour = pd.Series(hour == hora_salida, index=df.index)

    condicion_cobertura = (week_ret < umbral_ret).fillna(False)

    entries = (is_friday & at_entry_hour & condicion_cobertura).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_hour_arr = at_exit_hour.to_numpy()
    is_friday_arr = is_friday.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            forced_exit = (not is_friday_arr[i]) or exit_hour_arr[i] or (bars_since_entry >= hold_bars)
            if forced_exit:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0

        if entries_arr[i] and not in_position:
            in_position = True
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits