import pandas as pd
import numpy as np

PARAM_SPACE = {
    "asian_end_hour": (4, 9, "int"),
    "u_thresh": (0.10, 1.0, "float"),
    "atr_period": (10, 40, "int"),
    "hold_bars": (2, 20, "int"),
    "stop_mult": (0.5, 4.0, "float"),
}


def _session_asian_return(df, asian_end_hour):
    """
    Retorno acumulado del tramo asiático de cada día, disponible desde el
    cierre de la barra que marca el final de dicho tramo (hora local del
    índice = asian_end_hour - 1, última hora del tramo) hasta que empieza
    el siguiente tramo asiático del día siguiente.

    Se asume: tramo asiático = horas [0, asian_end_hour) de cada día.
    """
    hours = df.index.hour
    dates = df.index.normalize()

    # Precio de apertura del tramo asiático (primera barra del día, hora 0)
    is_session_start = (hours == 0)
    open_asian = pd.Series(np.where(is_session_start, df["open"], np.nan),
                            index=df.index)
    open_asian = open_asian.groupby(dates).ffill()

    # Retorno acumulado respecto a la apertura del tramo, calculado en cada barra
    running_ret = (df["close"] - open_asian) / open_asian

    # Solo es válido (congelado) al cerrar la última barra del tramo asiático
    is_asian_close = (hours == (asian_end_hour - 1))
    asian_ret_at_close = pd.Series(np.where(is_asian_close, running_ret, np.nan),
                                    index=df.index)

    # Se propaga hacia adelante dentro del mismo día (valor ya conocido,
    # no futuro) hasta que se reinicia al día siguiente
    asian_ret_frozen = asian_ret_at_close.groupby(dates).ffill()

    return asian_ret_frozen, hours


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=period, min_periods=period).mean()
    return atr


def indicators(df, asian_end_hour, u_thresh, atr_period, hold_bars, stop_mult):
    asian_ret_frozen, hours = _session_asian_return(df, asian_end_hour)
    atr = _atr(df, atr_period)
    atr_pct = atr / df["close"].shift(1)

    threshold_line = u_thresh * atr_pct

    is_europe_open = (hours == asian_end_hour)

    out = pd.DataFrame(index=df.index)
    out["asian_session_return"] = asian_ret_frozen
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["threshold_line"] = threshold_line
    out["is_europe_open"] = is_europe_open.astype(int)
    return out


def generate_signals(df, asian_end_hour, u_thresh, atr_period, hold_bars, stop_mult):
    ind = indicators(df, asian_end_hour, u_thresh, atr_period, hold_bars, stop_mult)

    entries = (
        (ind["is_europe_open"] == 1)
        & (ind["asian_session_return"] > ind["threshold_line"])
    ).fillna(False)

    atr = ind["atr"]

    entries_vals = entries.values
    close_vals = df["close"].values
    atr_vals = atr.values
    n = len(df)

    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_stop = (not np.isnan(stop_price)) and (close_vals[i] < stop_price)
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_price = np.nan
                # no permitir reentrada en la misma barra de salida
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            a = atr_vals[i]
            stop_price = entry_price - stop_mult * a if not np.isnan(a) else np.nan

    exits_series = pd.Series(exits, index=df.index)

    return entries, exits_series