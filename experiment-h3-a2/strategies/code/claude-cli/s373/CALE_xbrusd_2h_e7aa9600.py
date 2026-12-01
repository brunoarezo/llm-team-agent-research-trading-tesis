import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "hold_bars": (6, 30, "int"),
    "atr_period": (7, 21, "int"),
    "atr_mult": (1.0, 3.0, "float"),
}


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, dia_semana, hold_bars, atr_period, atr_mult):
    idx = df.index
    weekday = pd.Series(idx.weekday, index=idx)

    # Retorno diario (sobre barras intradía 2h) del día hábil anterior completo.
    day_key = pd.Series(idx.normalize(), index=idx)
    daily_close = df["close"].groupby(day_key).last()
    daily_open = df["open"].groupby(day_key).first()
    daily_return = (daily_close - daily_open) / daily_open

    # Retorno del día hábil anterior (shift(1) sobre serie diaria, sin lookahead)
    prev_day_return_daily = daily_return.shift(1)

    # Mapear de vuelta al índice intradía usando el día de cada barra
    prev_day_return = day_key.map(prev_day_return_daily)

    atr = _atr(df, atr_period)

    out = pd.DataFrame(index=idx)
    out["weekday"] = weekday
    out["prev_day_return"] = prev_day_return
    out["atr"] = atr
    out["is_target_weekday"] = (weekday == dia_semana).astype(int)
    out["is_first_bar_of_day"] = (day_key != day_key.shift(1)).astype(int)
    return out


def generate_signals(df, dia_semana, hold_bars, atr_period, atr_mult):
    ind = indicators(df, dia_semana, hold_bars, atr_period, atr_mult)
    idx = df.index

    is_first_bar = ind["is_first_bar_of_day"].astype(bool)
    is_target_day = ind["is_target_weekday"].astype(bool)
    prev_day_neg = ind["prev_day_return"] < 0

    entries = is_first_bar & is_target_day & prev_day_neg
    entries = entries.fillna(False)

    atr = ind["atr"]
    close = df["close"]
    low = df["low"]

    exits = pd.Series(False, index=idx)

    entry_positions = np.where(entries.values)[0]
    n = len(idx)

    for pos in entry_positions:
        entry_price = close.iloc[pos]
        entry_atr = atr.iloc[pos]
        if pd.isna(entry_atr):
            # Sin ATR disponible: salida solo por tiempo.
            stop_price = -np.inf
        else:
            stop_price = entry_price - atr_mult * entry_atr

        time_exit_pos = min(pos + hold_bars, n - 1)

        exit_pos = None
        for j in range(pos + 1, time_exit_pos + 1):
            if low.iloc[j] <= stop_price:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = time_exit_pos

        exits.iloc[exit_pos] = True

    return entries, exits