import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "hold_bars": (6, 120, "int"),
    "desp_min": (0.1, 3.0, "float"),
    "n_vol": (24, 168, "int"),
    "stop_lookback": (12, 48, "int"),
}


def indicators(df, hora_entrada, hold_bars, desp_min, n_vol, stop_lookback):
    close = df["close"]
    low = df["low"]

    # Retorno de 1h (causal)
    ret1 = close.pct_change()

    # Volatilidad de 1h sobre las últimas n_vol barras cerradas (causal)
    vol = ret1.rolling(n_vol, min_periods=n_vol).std()

    # Último cierre de viernes, propagado hacia adelante solo con info pasada
    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_friday = dow == 4
    friday_close = close.where(is_friday).ffill()

    # Desplazamiento acumulado desde el último cierre de viernes
    weekend_ret = (close - friday_close) / friday_close

    # Nivel de stop: mínimo de las stop_lookback barras previas (sin incluir la actual)
    stop_level = low.shift(1).rolling(stop_lookback, min_periods=stop_lookback).min()

    out = pd.DataFrame(
        {
            "ret1": ret1,
            "vol": vol,
            "friday_close": friday_close,
            "weekend_ret": weekend_ret,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hold_bars, desp_min, n_vol, stop_lookback):
    ind = indicators(df, hora_entrada, hold_bars, desp_min, n_vol, stop_lookback)

    close = df["close"]
    n = len(df)

    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    entry_time_mask = (dow == 0) & (hour == hora_entrada)

    weekend_ret = ind["weekend_ret"]
    vol = ind["vol"]
    stop_level = ind["stop_level"]

    valid = weekend_ret.notna() & vol.notna()
    cond = entry_time_mask & valid & (weekend_ret < 0) & (weekend_ret.abs() > desp_min * vol)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(cond.to_numpy())[0]

    last_exit_pos = -1
    for pos in entry_positions:
        if pos <= last_exit_pos:
            # ya hay una posición abierta de una entrada anterior; se ignora el solape
            continue

        entries.iloc[pos] = True

        target_pos = min(pos + hold_bars, n - 1)
        exit_pos = target_pos

        sl = stop_level.iloc[pos]
        if pd.notna(sl):
            for j in range(pos + 1, target_pos + 1):
                if close.iloc[j] < sl:
                    exit_pos = j
                    break

        exits.iloc[exit_pos] = True
        last_exit_pos = exit_pos

    return entries, exits