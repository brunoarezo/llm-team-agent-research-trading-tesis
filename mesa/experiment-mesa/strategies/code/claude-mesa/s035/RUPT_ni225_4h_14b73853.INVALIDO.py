import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_cap": (0.3, 2.0, "float"),
    "buf": (0.05, 0.6, "float"),
    "k_stop": (0.5, 3.0, "float"),
    "hold_bars": (2, 8, "int"),
}


def _broker_calendar(df):
    # Se asume que el índice del dataframe ya está en horario de bróker
    # (NY+7), de modo que las barras de 4h caen exactamente en las horas
    # 00, 04, 08, 12, 16, 20 de ese reloj.
    hour = df.index.hour
    day = df.index.normalize()
    return day, hour


def _core(df, w_cap, buf, k_stop, hold_bars):
    day, hour = _broker_calendar(df)

    asia_mask = pd.Series(np.isin(hour, [0, 4]), index=df.index)

    high_asia = df["high"].where(asia_mask)
    low_asia = df["low"].where(asia_mask)

    day_s = pd.Series(day, index=df.index)

    # RA_hi / RA_lo / RA del día de bróker d, construidos SOLO con las
    # barras de horas 00 y 04 de ese mismo día (n_open = 2, constante).
    RA_hi = high_asia.groupby(day_s).transform("max")
    RA_lo = low_asia.groupby(day_s).transform("min")
    RA = RA_hi - RA_lo

    # Serie diaria única de RA para construir la mediana de 20 días previos.
    ra_daily = (high_asia.groupby(day_s).max() - low_asia.groupby(day_s).min())
    ra_daily = ra_daily.sort_index()
    med20_daily = ra_daily.rolling(20, min_periods=20).median().shift(1)  # excluye el día actual

    med20_map = med20_daily.to_dict()
    med20 = day_s.map(med20_map)

    # ATR(20) causal sobre barras de 4h en precio.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    range_cap = w_cap * med20
    breakout_level = RA_hi + buf * atr20
    breakout_margin = df["close"] - breakout_level
    stop_distance = k_stop * atr20

    out = pd.DataFrame(
        {
            "RA": RA,
            "RA_hi": RA_hi,
            "RA_lo": RA_lo,
            "med20": med20,
            "atr20": atr20,
            "range_cap": range_cap,
            "breakout_level": breakout_level,
            "breakout_margin": breakout_margin,
            "stop_distance": stop_distance,
        },
        index=df.index,
    )
    out["hold_bars_const"] = float(hold_bars)

    eval_hour_mask = pd.Series(np.isin(hour, [8, 12, 16]), index=df.index)
    cond_range = RA <= range_cap
    cond_breakout = df["close"] > breakout_level
    raw_signal = (
        eval_hour_mask
        & cond_range
        & cond_breakout
        & RA.notna()
        & med20.notna()
        & atr20.notna()
    )
    out["raw_signal"] = raw_signal.astype(float)

    return out, hour


def indicators(df, w_cap, buf, k_stop, hold_bars):
    out, _ = _core(df, w_cap, buf, k_stop, hold_bars)
    return out


def generate_signals(df, w_cap, buf, k_stop, hold_bars):
    out, hour = _core(df, w_cap, buf, k_stop, hold_bars)
    raw_signal = out["raw_signal"].astype(bool)
    atr20 = out["atr20"]

    n = len(df)
    opens = df["open"].to_numpy()
    lows = df["low"].to_numpy()
    atr_vals = atr20.to_numpy()
    hours = np.asarray(hour)

    # La orden se ejecuta en la apertura de la barra siguiente al cierre
    # en que se evaluó la condición.
    entry_trigger = raw_signal.shift(1).fillna(False).to_numpy()
    signal_atr = atr20.shift(1).to_numpy()  # ATR fijado en la barra de señal (previa a la entrada)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_idx = -1
    bars_since_entry = 0
    pending_exit = False  # perforación/vencimiento ocurrido en barra hora 00, pendiente de ejecutar

    i = 0
    while i < n:
        if in_position:
            bars_since_entry += 1

            if pending_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_idx = -1
                bars_since_entry = 0
                pending_exit = False
                i += 1
                continue

            stop_level = entry_price - k_stop * entry_atr
            stop_breached = (not np.isnan(lows[i])) and (lows[i] <= stop_level)
            time_due = bars_since_entry >= hold_bars

            if stop_breached or time_due:
                if hours[i] == 0:
                    # Barra de hora 00:00 no operable: se posterga a hora 04:00.
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    entry_price = np.nan
                    entry_atr = np.nan
                    entry_idx = -1
                    bars_since_entry = 0
        else:
            if entry_trigger[i] and not np.isnan(signal_atr[i]):
                entries[i] = True
                in_position = True
                entry_price = opens[i]
                entry_atr = signal_atr[i]
                entry_idx = i
                bars_since_entry = 0
                pending_exit = False

        i += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s