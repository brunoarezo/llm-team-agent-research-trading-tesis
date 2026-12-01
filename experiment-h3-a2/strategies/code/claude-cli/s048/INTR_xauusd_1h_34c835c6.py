import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (6, 13, "int"),
    "vent_barras": (3, 8, "int"),
    "atr_n": (10, 30, "int"),
    "k": (0.3, 2.0, "float"),
    "hold_bars": (2, 10, "int"),
}


def _session_window_stats(df, hora_ini, vent_barras):
    """Para cada barra, calcula estadísticos de la ventana de solapamiento
    (hora_ini .. hora_ini+vent_barras-1) correspondiente a SU sesión (día),
    usando solo información ya cerrada (nunca la barra en curso ni futuras)."""
    idx = df.index
    hours = idx.hour
    day = idx.normalize()

    in_window = (hours >= hora_ini) & (hours < hora_ini + vent_barras)

    # Retorno acumulado dentro de la ventana: close actual / open de la
    # primera barra de la ventana del día - 1
    open_ = df["open"]
    close = df["close"]
    low = df["low"]

    df_tmp = pd.DataFrame({
        "day": day,
        "in_window": in_window,
        "open": open_,
        "close": close,
        "low": low,
        "volume": df["volume"],
    }, index=idx)

    # Primer open de la ventana por día (solo entre las barras marcadas in_window)
    win_only = df_tmp[df_tmp["in_window"]]
    first_open_by_day = win_only.groupby("day")["open"].first()
    min_low_by_day = win_only.groupby("day")["low"].cummin()
    # cummin ya viene indexado igual que win_only, alineamos por día luego
    last_close_by_day_cum = win_only.groupby("day")["close"]
    # retorno acumulado hasta cada barra de la ventana (usando su propio close)
    ret_acum = win_only["close"] / win_only.groupby("day")["open"].transform("first") - 1.0
    vol_acum = win_only.groupby("day")["volume"].cumsum()
    low_min_acum = win_only.groupby("day")["low"].cummin()

    ret_acum_full = pd.Series(np.nan, index=idx)
    ret_acum_full.loc[ret_acum.index] = ret_acum.values

    vol_acum_full = pd.Series(np.nan, index=idx)
    vol_acum_full.loc[vol_acum.index] = vol_acum.values

    low_min_full = pd.Series(np.nan, index=idx)
    low_min_full.loc[low_min_acum.index] = low_min_acum.values

    # Propagar (forward-fill) el último valor conocido de la ventana ya
    # CERRADA de cada día hacia las barras posteriores del mismo día,
    # marcando el momento en que la ventana termina.
    is_last_bar_of_window = in_window & ~np.r_[in_window[1:], False]
    # Nota: lo anterior detecta transición dentro-> fuera solo aproximada;
    # se usa un enfoque más robusto abajo por día.

    result = pd.DataFrame({
        "in_window": in_window,
        "ret_acum": ret_acum_full,
        "vol_acum": vol_acum_full,
        "low_min_acum": low_min_full,
    }, index=idx)
    result["day"] = day

    return result


def _closed_window_snapshot(df, hora_ini, vent_barras):
    """Devuelve, para cada barra, el retorno de la ventana completa
    (definitivo, sin mirar al futuro), el volumen agregado de la ventana
    y el mínimo de la ventana, disponibles ÚNICAMENTE a partir de la barra
    siguiente al cierre de la ventana (misma sesión) hasta el final del día."""
    idx = df.index
    hours = idx.hour
    day = idx.normalize()
    in_window = (hours >= hora_ini) & (hours < hora_ini + vent_barras)

    tmp = pd.DataFrame({
        "day": day,
        "in_window": in_window,
        "open": df["open"],
        "close": df["close"],
        "low": df["low"],
        "volume": df["volume"],
    }, index=idx)

    win = tmp[tmp["in_window"]]
    grp = win.groupby("day")
    window_open = grp["open"].first()
    window_close = grp["close"].last()
    window_low_min = grp["low"].min()
    window_vol_sum = grp["volume"].sum()
    window_ret = window_close / window_open - 1.0
    window_end_ts = grp.apply(lambda g: g.index[-1])

    ret_map = window_ret.to_dict()
    vol_map = window_vol_sum.to_dict()
    lowmin_map = window_low_min.to_dict()
    end_ts_map = window_end_ts.to_dict()

    ret_closed = pd.Series(np.nan, index=idx)
    vol_closed = pd.Series(np.nan, index=idx)
    lowmin_closed = pd.Series(np.nan, index=idx)

    for d, end_ts in end_ts_map.items():
        mask = (day == d) & (idx > end_ts)
        ret_closed.loc[mask] = ret_map[d]
        vol_closed.loc[mask] = vol_map[d]
        lowmin_closed.loc[mask] = lowmin_map[d]

    return ret_closed, vol_closed, lowmin_closed


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, hora_ini, vent_barras, atr_n, k, hold_bars):
    ret_closed, vol_closed, lowmin_closed = _closed_window_snapshot(df, hora_ini, vent_barras)
    atr = _atr(df, atr_n)

    day = df.index.normalize()
    vol_series = pd.Series(vol_closed.values, index=df.index)
    vol_by_day = vol_series.groupby(day).first()  # un valor por día (constante dentro del día)
    vol_med20 = vol_by_day.rolling(window=20, min_periods=5).median().shift(1)
    vol_med20_full = day.map(vol_med20).astype(float)
    vol_med20_full = pd.Series(vol_med20_full, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["window_ret_closed"] = ret_closed
    out["window_vol_closed"] = vol_closed
    out["window_vol_median20"] = vol_med20_full
    out["window_low_min_closed"] = lowmin_closed
    out["atr"] = atr
    out["ret_over_atr"] = ret_closed / atr.replace(0, np.nan)

    return out


def generate_signals(df, hora_ini, vent_barras, atr_n, k, hold_bars):
    ind = indicators(df, hora_ini, vent_barras, atr_n, k, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ret_closed = ind["window_ret_closed"]
    vol_closed = ind["window_vol_closed"]
    vol_med20 = ind["window_vol_median20"]
    atr = ind["atr"]
    low_min = ind["window_low_min_closed"]

    day = df.index.normalize()
    # Detectamos la PRIMERA barra en la que la ventana ya está cerrada y
    # disponible para esa sesión (transición de NaN -> valor, o cambio de
    # valor respecto a la barra previa dentro del mismo día): usamos el
    # primer índice de cada día donde ret_closed deja de ser NaN.
    valid = ret_closed.notna() & vol_closed.notna() & vol_med20.notna() & atr.notna()
    first_valid_per_day = valid & (day != day.to_series().shift(1).values)
    # más robusto: primera barra válida tras haber sido NaN en la barra anterior
    prev_valid = valid.shift(1).fillna(False)
    is_first_signal_bar = valid & (~prev_valid)

    cond_ret = ret_closed > (k * atr / df["close"].replace(0, np.nan))
    # Nota: comparamos retorno (fracción) contra k*ATR expresado en fracción
    # del precio para que ambos tengan las mismas unidades relativas.
    cond_vol = vol_closed > vol_med20

    signal_bar = is_first_signal_bar & cond_ret.fillna(False) & cond_vol.fillna(False)

    idx_pos = {ts: i for i, ts in enumerate(df.index)}
    signal_positions = np.where(signal_bar.values)[0]

    in_trade_until = -1
    for pos in signal_positions:
        entry_pos = pos + 1
        if entry_pos >= n:
            continue
        if entry_pos <= in_trade_until:
            continue
        entries.iloc[entry_pos] = True

        ref_low = low_min.iloc[pos]
        exit_pos = min(entry_pos + hold_bars, n - 1)

        stop_hit_pos = None
        for j in range(entry_pos, min(entry_pos + hold_bars, n - 1) + 1):
            if df["close"].iloc[j] < ref_low:
                stop_hit_pos = j
                break

        if stop_hit_pos is not None:
            final_exit_pos = stop_hit_pos
        else:
            final_exit_pos = exit_pos

        exits.iloc[final_exit_pos] = True
        in_trade_until = final_exit_pos

    return entries, exits