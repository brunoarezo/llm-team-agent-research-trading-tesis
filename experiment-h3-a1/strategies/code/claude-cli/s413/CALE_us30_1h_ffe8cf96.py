import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_dia_bps": (15, 180, "float"),
    "n_vol": (6, 60, "int"),
    "hold_bars": (1, 10, "int"),
    "tp_bps": (20, 200, "float"),
    "stop_bps": (60, 400, "float"),
}


def _session_day_return(df):
    """Retorno acumulado del día en curso, medido solo con barras ya
    cerradas: desde la apertura de la primera barra del día hasta el
    cierre de la barra actual. Se reinicia cada día calendario (UTC)."""
    day_key = df.index.normalize()
    day_open = df["open"].groupby(day_key).transform("first")
    day_return_bps = (df["close"] - day_open) / day_open * 10000.0
    return day_return_bps


def indicators(df, umbral_dia_bps, n_vol, hold_bars, tp_bps, stop_bps):
    close = df["close"]

    # Retorno acumulado intradía (bps), solo con información pasada.
    day_return_bps = _session_day_return(df)

    # Volatilidad realizada de las últimas n_vol barras (retornos log).
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=n_vol, min_periods=n_vol).std()

    # Mediana de esa volatilidad sobre las últimas 300 barras (solo pasado).
    vol_median_300 = realized_vol.rolling(window=300, min_periods=n_vol).median()

    # Hora UTC de cada barra, para ubicar el tramo de entrada.
    hour_utc = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["day_return_bps"] = day_return_bps
    out["realized_vol"] = realized_vol
    out["vol_median_300"] = vol_median_300
    out["hour_utc"] = hour_utc
    out["vol_ratio"] = realized_vol / vol_median_300
    return out


def generate_signals(df, umbral_dia_bps, n_vol, hold_bars, tp_bps, stop_bps):
    ind = indicators(df, umbral_dia_bps, n_vol, hold_bars, tp_bps, stop_bps)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Condición de entrada: hora fija (19:00 UTC, penúltima barra de la
    # sesión americana), día en curso bajista más allá del umbral, y
    # volatilidad realizada por encima de su mediana reciente.
    is_entry_hour = ind["hour_utc"] == 19
    day_down_enough = ind["day_return_bps"] < -umbral_dia_bps
    vol_elevated = ind["vol_ratio"] > 1.0

    entry_condition = is_entry_hour & day_down_enough & vol_elevated
    entry_condition = entry_condition.fillna(False)

    close_arr = close.values
    entry_cond_arr = entry_condition.values
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
        else:
            bars_held = i - entry_idx
            pnl_bps = (close_arr[i] - entry_price) / entry_price * 10000.0

            hit_time = bars_held >= hold_bars
            hit_tp = pnl_bps >= tp_bps
            hit_stop = pnl_bps <= -stop_bps

            if hit_time or hit_tp or hit_stop:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits