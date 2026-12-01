import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_cierre": (14, 19, "int"),   # hora (según el índice de datos) de la barra que contiene el cierre del contado alemán
    "umbral_r": (0.3, 3.0, "float"),  # umbral de r_cierre, en múltiplos de la sigma horaria (vent_n)
    "vent_n": (10, 60, "int"),        # ventana compartida: sigma de retornos horarios y media móvil de régimen
    "hold_bars": (1, 8, "int"),       # barras mantenidas contando la barra de entrada como la nº 1
    "stop_sigma": (0.5, 4.0, "float"),# stop de protección, en múltiplos de la sigma horaria vigente en la entrada
}


def indicators(df, hora_cierre, umbral_r, vent_n, hold_bars, stop_sigma):
    close = df["close"]
    open_ = df["open"]

    # Retorno intrabarra open->close de cada barra (candidato a r_cierre)
    r_cierre = close / open_ - 1.0

    # Volatilidad horaria vigente: sigma de los retornos close/close de las últimas vent_n barras cerradas
    hourly_ret = close.pct_change()
    vol = hourly_ret.rolling(window=vent_n, min_periods=vent_n).std()

    # Filtro de régimen: media móvil de cierres sobre la misma ventana
    ma = close.rolling(window=vent_n, min_periods=vent_n).mean()
    close_minus_ma = close - ma

    # Barra que contiene el cierre del contado (según la hora del índice)
    is_close_bar = (df.index.hour == hora_cierre).astype(float)

    # Umbral dinámico (negativo) expresado en unidades de retorno
    umbral_dinamico = -umbral_r * vol

    out = pd.DataFrame(index=df.index)
    out["r_cierre"] = r_cierre
    out["vol_horaria"] = vol
    out["ma_close"] = ma
    out["close_minus_ma"] = close_minus_ma
    out["is_close_bar"] = is_close_bar
    out["umbral_dinamico"] = umbral_dinamico
    return out


def generate_signals(df, hora_cierre, umbral_r, vent_n, hold_bars, stop_sigma):
    ind = indicators(df, hora_cierre, umbral_r, vent_n, hold_bars, stop_sigma)

    close = df["close"]
    open_ = df["open"]

    is_close_bar = df.index.hour == hora_cierre
    regime_ok = close > ind["ma_close"]
    r_cierre = ind["r_cierre"]
    vol = ind["vol_horaria"]

    # Desequilibrio de cierre a la baja, dentro de régimen alcista de fondo -> se dispara en la barra de cierre
    raw_signal = (
        is_close_bar
        & (r_cierre < ind["umbral_dinamico"])
        & regime_ok
        & vol.notna()
        & ind["ma_close"].notna()
    )
    raw_signal = raw_signal.fillna(False)

    # La entrada real ocurre en la apertura de la barra siguiente a la barra de cierre
    raw_entry_signal = raw_signal.shift(1).fillna(False).to_numpy(dtype=bool)

    n = len(df)
    close_arr = close.to_numpy(dtype=float)
    open_arr = open_.to_numpy(dtype=float)
    vol_arr = vol.to_numpy(dtype=float)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_index = -1
    entry_price = np.nan
    vol_at_entry = np.nan

    for i in range(n):
        if not in_position and raw_entry_signal[i]:
            v_e = vol_arr[i - 1] if i - 1 >= 0 else np.nan
            if not np.isnan(v_e):
                in_position = True
                entry_index = i
                entry_price = open_arr[i]
                vol_at_entry = v_e
                entries_arr[i] = True

        if in_position:
            bars_since_entry = i - entry_index + 1  # la propia barra de entrada cuenta como 1
            cum_ret = close_arr[i] / entry_price - 1.0

            stop_hit = (not np.isnan(vol_at_entry)) and (cum_ret < -stop_sigma * vol_at_entry)
            time_hit = bars_since_entry >= hold_bars

            if stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_index = -1
                entry_price = np.nan
                vol_at_entry = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits