import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini_asia": (0, 4, "int"),
    "hora_fin_asia": (5, 8, "int"),
    "hora_entrada": (7, 10, "int"),
    "umbral_ret": (0.15, 1.2, "float"),
    "hold_bars": (2, 12, "int"),
}


def _session_stats(df, hora_ini_asia, hora_fin_asia):
    hours = df.index.hour
    dates = df.index.normalize()

    in_session = (hours >= hora_ini_asia) & (hours < hora_fin_asia)

    close_s = pd.Series(np.where(in_session, df["close"].values, np.nan), index=df.index)
    high_s = pd.Series(np.where(in_session, df["high"].values, np.nan), index=df.index)
    low_s = pd.Series(np.where(in_session, df["low"].values, np.nan), index=df.index)

    day_key = pd.Series(dates, index=df.index)

    session_open = close_s.groupby(day_key).transform(
        lambda s: s.ffill().where(s.notna().cummax() & s.isna(), s).ffill()
    )
    # session open: primer close no-nulo de la ventana asiática, propagado hacia adelante
    first_close = close_s.groupby(day_key).transform(lambda s: s.bfill().ffill() if False else s)
    session_first = close_s.groupby(day_key).apply(lambda s: s.ffill()).reset_index(level=0, drop=True)
    session_open_val = close_s.groupby(day_key).transform("first")

    session_close_running = close_s.groupby(day_key).ffill()
    session_high_running = high_s.groupby(day_key).cummax()
    session_low_running = low_s.groupby(day_key).cummin()

    return session_open_val, session_close_running, session_high_running, session_low_running, in_session, day_key


def indicators(df, hora_ini_asia, hora_fin_asia, hora_entrada, umbral_ret, hold_bars):
    hours = df.index.hour

    (session_open_val, session_close_running, session_high_running,
     session_low_running, in_session, day_key) = _session_stats(df, hora_ini_asia, hora_fin_asia)

    atr_n = 14
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    asia_ret = session_close_running - session_open_val
    asia_range = session_high_running - session_low_running
    asia_pos_in_range = (session_close_running - session_low_running) / asia_range.replace(0, np.nan)

    asia_ret_atr = asia_ret / atr.replace(0, np.nan)

    # Congelar (último valor de la ventana asiática cerrada) para usar en la barra de entrada.
    last_asia_ret_atr = asia_ret_atr.where(in_session).groupby(day_key).ffill()
    last_asia_pos = asia_pos_in_range.where(in_session).groupby(day_key).ffill()
    last_asia_low = session_low_running.where(in_session).groupby(day_key).ffill()
    last_asia_high = session_high_running.where(in_session).groupby(day_key).ffill()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["asia_ret_atr"] = last_asia_ret_atr
    out["asia_pos_in_range"] = last_asia_pos
    out["asia_low"] = last_asia_low
    out["asia_high"] = last_asia_high
    out["hour"] = hours
    return out


def generate_signals(df, hora_ini_asia, hora_fin_asia, hora_entrada, umbral_ret, hold_bars):
    ind = indicators(df, hora_ini_asia, hora_fin_asia, hora_entrada, umbral_ret, hold_bars)

    is_entry_hour = ind["hour"] == hora_entrada

    ret_ok = ind["asia_ret_atr"] > umbral_ret
    pos_ok = ind["asia_pos_in_range"] > (2.0 / 3.0)

    entries = (is_entry_hour & ret_ok & pos_ok).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    asia_low_arr = ind["asia_low"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    position_open = False
    bars_in_pos = 0
    entry_asia_low = np.nan

    for i in range(n):
        if position_open:
            bars_in_pos += 1
            invalidated = (not np.isnan(entry_asia_low)) and (close_arr[i] < entry_asia_low)
            if bars_in_pos >= hold_bars or invalidated:
                exits_arr[i] = True
                position_open = False
                bars_in_pos = 0
                entry_asia_low = np.nan
        if not position_open and entries_arr[i]:
            position_open = True
            bars_in_pos = 0
            entry_asia_low = asia_low_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits