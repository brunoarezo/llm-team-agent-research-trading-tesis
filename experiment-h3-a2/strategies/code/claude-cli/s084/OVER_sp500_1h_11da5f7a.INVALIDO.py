import pandas as pd
import numpy as np

PARAM_SPACE = {
    "session_open_hour": (0, 12, "int"),
    "session_close_hour": (12, 23, "int"),
    "ret_pct": (0.1, 0.5, "float"),
    "lookback_days": (10, 120, "int"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, session_open_hour, session_close_hour, ret_pct, lookback_days, hold_max):
    idx = df.index
    session_date = idx.normalize()

    is_open_bar = (idx.hour == session_open_hour)
    is_close_bar = (idx.hour == session_close_hour - 1)

    # Precio de referencia de apertura de sesion: se fija en la barra de
    # apertura y se propaga SOLO hacia adelante (ffill), nunca hacia atras,
    # y nunca cruza de una fecha a otra (groupby por fecha).
    open_mark = pd.Series(np.where(is_open_bar, df["close"].values, np.nan), index=idx)
    open_price = open_mark.groupby(session_date).ffill()

    # Retorno acumulado desde la apertura de la sesion hasta la barra actual.
    # Es causal en TODAS las barras: en la barra t solo usa close[t] y el
    # close de la apertura de esa misma sesion (barra pasada o igual a t).
    session_return = df["close"] / open_price - 1.0
    session_return = session_return.replace([np.inf, -np.inf], np.nan)

    # Serie diaria de retornos de sesion, registrada UNICAMENTE en la barra
    # de cierre de cada dia.
    close_only = session_return.where(is_close_bar)
    daily_close_return = close_only.dropna()

    # Percentil movil calculado con los lookback_days valores diarios
    # ANTERIORES al dia actual (shift(1) excluye el propio dia), luego se
    # reindexa a todas las barras con ffill: el valor solo se propaga hacia
    # adelante, jamas se usa un dato del futuro.
    past_quantile = (
        daily_close_return.shift(1)
        .rolling(lookback_days, min_periods=lookback_days)
        .quantile(ret_pct)
    )
    rolling_threshold = past_quantile.reindex(idx, method="ffill")

    entry_threshold = np.minimum(0.0, rolling_threshold)

    out = pd.DataFrame(index=idx)
    out["session_return"] = session_return
    out["rolling_threshold"] = rolling_threshold
    out["entry_threshold"] = entry_threshold
    out["is_open_bar"] = is_open_bar.astype(float)
    out["is_close_bar"] = is_close_bar.astype(float)
    return out


def generate_signals(df, session_open_hour, session_close_hour, ret_pct, lookback_days, hold_max):
    ind = indicators(df, session_open_hour, session_close_hour, ret_pct, lookback_days, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_bar = ind["is_close_bar"].to_numpy(dtype=bool)
    open_bar = ind["is_open_bar"].to_numpy(dtype=bool)
    sess_ret = ind["session_return"].to_numpy()
    thr = ind["entry_threshold"].to_numpy()

    valid = ~np.isnan(sess_ret) & ~np.isnan(thr)
    raw_entry = close_bar & valid & (sess_ret <= thr)

    in_position = False
    bars_since_entry = 0

    entries_arr = entries.to_numpy()
    exits_arr = exits.to_numpy()

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if open_bar[i] or bars_since_entry >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0

        if not in_position and raw_entry[i]:
            entries_arr[i] = True
            in_position = True
            bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits