import pandas as pd
import numpy as np

# --- Ventana fija (no es parametro libre): dias de historia para el ATR diario ---
ATR_DAYS = 14

PARAM_SPACE = {
    "asia_start_hour": (0, 6, "int"),      # hora UTC de inicio de la ventana asiatica
    "asia_len_hours": (4, 12, "int"),      # duracion en horas de la ventana asiatica
    "umbral_ret": (0.0003, 0.006, "float"),# retorno minimo del tramo asiatico para considerar largo
    "rango_max": (0.2, 0.9, "float"),      # rango asiatico maximo, en multiplos del ATR diario
    "hold_bars": (2, 12, "int"),           # barras de 1h que se mantiene la posicion
}


def _asia_stats(df, asia_start_hour, asia_len_hours):
    """Calcula, sin usar informacion futura, las estadisticas de la ventana
    asiatica de cada dia y las alinea con el indice horario original.
    Los valores que dependen del cierre de la ventana (close_fin, high, low,
    range, ret) solo quedan expuestos desde la barra de apertura europea en
    adelante (entry_hour); antes de esa hora valen NaN."""
    idx = df.index
    hour = idx.hour
    date = pd.Series(idx.normalize(), index=idx)

    asia_end_hour = asia_start_hour + asia_len_hours - 1
    entry_hour = asia_start_hour + asia_len_hours

    asia_mask = (hour >= asia_start_hour) & (hour <= asia_end_hour)
    known_mask = hour >= entry_hour

    masked_close = df["close"].where(asia_mask)
    masked_high = df["high"].where(asia_mask)
    masked_low = df["low"].where(asia_mask)

    day_close_start = masked_close.groupby(date).first()
    day_close_end = masked_close.groupby(date).last()
    day_high = masked_high.groupby(date).max()
    day_low = masked_low.groupby(date).min()

    close_start_full = date.map(day_close_start)
    close_end_full = date.map(day_close_end)
    high_full = date.map(day_high)
    low_full = date.map(day_low)

    ret_asia_raw = close_end_full / close_start_full - 1.0
    range_asia_raw = high_full - low_full

    ret_asia = ret_asia_raw.where(known_mask)
    range_asia = range_asia_raw.where(known_mask)
    asia_close_end = close_end_full.where(known_mask)
    asia_high = high_full.where(known_mask)
    asia_low = low_full.where(known_mask)

    # valor del minimo asiatico "conocido", arrastrado hacia adelante en el
    # tiempo (solo usa informacion ya publicada en el pasado, nunca futura)
    asia_low_active = low_full.where(known_mask).ffill()

    return pd.DataFrame(
        {
            "asia_close_start": close_start_full.where(hour >= asia_start_hour),
            "asia_close_end": asia_close_end,
            "asia_high": asia_high,
            "asia_low": asia_low,
            "asia_ret": ret_asia,
            "asia_range": range_asia,
            "asia_low_active": asia_low_active,
            "entry_hour_flag": (hour == entry_hour).astype(int),
        },
        index=idx,
    )


def _daily_atr(df, asia_start_hour, asia_len_hours):
    """ATR diario calculado sobre barras diarias derivadas del propio
    dataframe, retrasado un dia completo para que en cualquier bara del dia D
    solo se use informacion de dias ya cerrados (D-1 hacia atras)."""
    daily = df.resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    )
    daily = daily.dropna(subset=["close"])

    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(ATR_DAYS, min_periods=ATR_DAYS).mean()
    atr_lagged = atr.shift(1)  # solo dias ya completamente cerrados antes de hoy

    date = pd.Series(df.index.normalize(), index=df.index)
    atr_full = date.map(atr_lagged)
    return atr_full


def indicators(df, asia_start_hour, asia_len_hours, umbral_ret, rango_max, hold_bars):
    stats = _asia_stats(df, asia_start_hour, asia_len_hours)
    atr_daily = _daily_atr(df, asia_start_hour, asia_len_hours)

    out = stats.copy()
    out["atr_daily"] = atr_daily
    out["rango_max_atr"] = rango_max * atr_daily
    out["umbral_ret_param"] = umbral_ret
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, asia_start_hour, asia_len_hours, umbral_ret, rango_max, hold_bars):
    ind = indicators(df, asia_start_hour, asia_len_hours, umbral_ret, rango_max, hold_bars)

    hour = df.index.hour
    entry_hour = asia_start_hour + asia_len_hours

    cond_hour = hour == entry_hour
    cond_ret = ind["asia_ret"] > umbral_ret
    cond_range = ind["asia_range"] < (rango_max * ind["atr_daily"])

    raw_entry = (cond_hour & cond_ret & cond_range).fillna(False).to_numpy()

    low = df["low"].to_numpy()
    stop_low_arr = ind["asia_low_active"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    current_stop = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0
                current_stop = stop_low_arr[i]
        else:
            bars_in_pos += 1
            hit_stop = (not np.isnan(current_stop)) and (low[i] < current_stop)
            time_exit = bars_in_pos >= hold_bars
            if hit_stop or time_exit or i == n - 1:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                current_stop = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits