import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_umbral": (0.1, 1.2, "float"),
    "min_recuperacion": (0.05, 0.9, "float"),
    "n_trend": (10, 100, "int"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, gap_umbral, min_recuperacion, n_trend, atr_n, hold_bars):
    idx = df.index
    day = pd.Series(pd.DatetimeIndex(idx).normalize(), index=idx)

    # Primera barra de cada día de negociación: cambio de fecha respecto a la barra anterior.
    is_first_bar = day != day.shift(1)
    if len(is_first_bar) > 0:
        is_first_bar.iloc[0] = True

    # Barras diarias sintéticas construidas a partir de las horarias (solo agregación intradía).
    daily_open = df["open"].groupby(day).first()
    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()
    daily_close = df["close"].groupby(day).last()

    prev_daily_close = daily_close.shift(1)
    tr1 = daily_high - daily_low
    tr2 = (daily_high - prev_daily_close).abs()
    tr3 = (daily_low - prev_daily_close).abs()
    daily_tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    daily_atr = daily_tr.rolling(atr_n, min_periods=atr_n).mean()

    # Para el día D solo se puede usar lo que ya cerró en D-1: cierre previo y ATR hasta D-1.
    ref_close_by_day = daily_close.shift(1)
    ref_atr_by_day = daily_atr.shift(1)

    ref_close_h = day.map(ref_close_by_day)
    ref_atr_h = day.map(ref_atr_by_day)

    gap_abs = df["open"] - ref_close_h
    gap_rel = gap_abs / ref_atr_h.replace(0.0, np.nan)

    bar_range = (df["high"] - df["low"]).replace(0.0, np.nan)
    recovery_ratio = (df["close"] - df["low"]) / bar_range

    sma_trend = df["close"].rolling(n_trend, min_periods=n_trend).mean()

    out = pd.DataFrame(index=idx)
    out["is_first_bar_of_day"] = is_first_bar.astype(float)
    out["gap_rel"] = gap_rel
    out["recovery_ratio"] = recovery_ratio
    out["sma_trend"] = sma_trend
    out["ref_atr"] = ref_atr_h
    out["ref_close"] = ref_close_h
    return out


def generate_signals(df, gap_umbral, min_recuperacion, n_trend, atr_n, hold_bars):
    ind = indicators(df, gap_umbral, min_recuperacion, n_trend, atr_n, hold_bars)

    is_first_bar = ind["is_first_bar_of_day"] > 0.5
    gap_signal = ind["gap_rel"] <= -gap_umbral               # (a) hueco bajista suficiente
    recovery_signal = ind["recovery_ratio"] >= min_recuperacion  # (b) venta ya absorbida
    trend_signal = df["close"] > ind["sma_trend"]              # (c) no comprar en tendencia bajista

    entries = (is_first_bar & gap_signal & recovery_signal & trend_signal).fillna(False)
    entries = entries.astype(bool)

    exits = pd.Series(False, index=df.index)

    idx = df.index
    day = pd.Series(pd.DatetimeIndex(idx).normalize(), index=idx)
    n = len(df)
    closes = df["close"].to_numpy()
    lows = df["low"].to_numpy()
    day_vals = day.to_numpy()

    # Posición (entero) de la última barra de cada día.
    last_pos_of_day = {}
    for pos in range(n):
        last_pos_of_day[day_vals[pos]] = pos

    entry_positions = np.flatnonzero(entries.to_numpy())

    for i in entry_positions:
        d = day_vals[i]
        last_pos = last_pos_of_day[d]
        target_pos = min(i + hold_bars, last_pos)  # nunca se mantiene la noche

        entry_low = lows[i]
        exit_pos = target_pos
        # Invalidación anticipada: el cierre perfora el mínimo de la barra de entrada.
        for p in range(i + 1, target_pos + 1):
            if closes[p] < entry_low:
                exit_pos = p
                break

        if exit_pos <= i:
            exit_pos = i  # borde: entrada ya en la última barra disponible del día

        exits.iloc[exit_pos] = True

    return entries, exits