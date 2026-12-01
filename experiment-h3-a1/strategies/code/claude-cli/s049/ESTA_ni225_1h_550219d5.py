import pandas as pd
import numpy as np

PARAM_SPACE = {
    "open_jp_hour": (0, 4, "int"),
    "close_jp_hour": (6, 10, "int"),
    "entry_hour": (11, 15, "int"),
    "max_day_ret": (0.002, 0.02, "float"),
    "trend_n": (5, 40, "int"),
}


def _session_jp_return(df, open_jp_hour, close_jp_hour):
    """Retorno de la sesión de contado japonesa de cada día:
    close de la barra close_jp_hour / open de la barra open_jp_hour - 1,
    propagado (ffill) hacia adelante dentro del mismo día hasta el día siguiente."""
    hours = df.index.hour
    dates = df.index.normalize()

    open_mask = hours == (open_jp_hour % 24)
    close_mask = hours == (close_jp_hour % 24)

    open_px = pd.Series(np.where(open_mask, df["open"].values, np.nan), index=df.index)
    close_px = pd.Series(np.where(close_mask, df["close"].values, np.nan), index=df.index)

    # Para cada día, valor único de open y close de la sesión JP (sin mirar al futuro:
    # se calcula por día calendario y solo se usa desde que ambas barras ya cerraron)
    day_open = open_px.groupby(dates).transform("first")
    day_close = close_px.groupby(dates).transform("first")

    session_ret_raw = day_close / day_open - 1.0

    # Solo disponible (no NaN) a partir de la barra close_jp_hour de ese mismo día;
    # antes de esa barra, no se conoce el cierre de la sesión JP de hoy.
    known_mask = hours >= (close_jp_hour % 24)
    session_ret = pd.Series(np.where(known_mask, session_ret_raw.values, np.nan), index=df.index)
    session_ret = session_ret.groupby(dates).ffill()
    return session_ret


def indicators(df, open_jp_hour, close_jp_hour, entry_hour, max_day_ret, trend_n):
    hours = df.index.hour

    session_jp_ret = _session_jp_return(df, open_jp_hour, close_jp_hour)

    # Aproximación de "cierre diario" muestreando el close en la barra entry_hour
    # de cada día (serie sparse), y su media móvil de trend_n observaciones pasadas.
    entry_mask = hours == (entry_hour % 24)
    entry_close = pd.Series(np.where(entry_mask, df["close"].values, np.nan), index=df.index)
    entry_close_only = entry_close.dropna()
    trend_ma_at_entries = entry_close_only.rolling(trend_n, min_periods=trend_n).mean()
    # Se reindexa sobre todo el df y se propaga (ffill) solo hacia adelante:
    # el valor de la media en una barra entry_hour usa exclusivamente cierres
    # de entry_hour de días anteriores (no incluye el del día actual).
    trend_ma_shifted = trend_ma_at_entries.reindex(df.index)
    trend_ma_prev = trend_ma_shifted.shift(1).groupby(df.index.normalize()).ffill()
    # En la barra entry_hour concreta, el valor relevante es el último calculado
    # antes de esa misma barra (excluye el cierre de hoy).
    trend_ma = pd.Series(np.nan, index=df.index)
    trend_ma.loc[entry_mask] = trend_ma_at_entries.shift(1).reindex(df.index[entry_mask])

    out = pd.DataFrame(index=df.index)
    out["session_jp_ret"] = session_jp_ret
    out["trend_ma_entry"] = trend_ma
    out["close"] = df["close"]
    out["is_entry_bar"] = entry_mask
    out["is_open_jp_bar"] = hours == (open_jp_hour % 24)
    out["is_close_jp_bar"] = hours == (close_jp_hour % 24)
    return out


def generate_signals(df, open_jp_hour, close_jp_hour, entry_hour, max_day_ret, trend_n):
    ind = indicators(df, open_jp_hour, close_jp_hour, entry_hour, max_day_ret, trend_n)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_bar_idx = np.flatnonzero(ind["is_entry_bar"].values)
    session_ret_vals = ind["session_jp_ret"].values
    trend_ma_vals = ind["trend_ma_entry"].values
    close_vals = df["close"].values

    long_ent_idx = []
    for i in entry_bar_idx:
        sret = session_ret_vals[i]
        tma = trend_ma_vals[i]
        if np.isnan(sret) or np.isnan(tma):
            continue
        cond_no_strong_up = sret < max_day_ret
        cond_uptrend = close_vals[i] > tma
        if cond_no_strong_up and cond_uptrend:
            long_ent_idx.append(i)

    entries.iloc[long_ent_idx] = True

    # Salida: primera barra entry_hour siguiente (día posterior) tras cada entrada,
    # o forzada tras hold_max barras si no aparece a tiempo.
    hold_max = 48  # protección fija (~2 días de barras 1h) contra festivos/huecos
    entry_bar_set_sorted = entry_bar_idx  # ya ordenado ascendente

    for e_i in long_ent_idx:
        # buscar el siguiente entry_hour bar estrictamente posterior a e_i
        pos = np.searchsorted(entry_bar_set_sorted, e_i, side="right")
        forced_limit = min(e_i + hold_max, n - 1)
        if pos < len(entry_bar_set_sorted):
            next_entry_bar = entry_bar_set_sorted[pos]
        else:
            next_entry_bar = None

        if next_entry_bar is not None and next_entry_bar <= forced_limit:
            exits.iloc[next_entry_bar] = True
        else:
            exits.iloc[forced_limit] = True

    return entries, exits