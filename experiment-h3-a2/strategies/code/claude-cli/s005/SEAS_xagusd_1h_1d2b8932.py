import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_bars": (10, 30, "int"),
    "atr_period": (10, 30, "int"),
    "atr_mult": (1.0, 2.5, "float"),
    "sma_period": (100, 300, "int"),
    "decile_thresh": (0.80, 0.95, "float"),
}


def indicators(df, hold_bars, atr_period, atr_mult, sma_period, decile_thresh):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # SMA de tendencia estructural
    sma = close.rolling(sma_period, min_periods=sma_period).mean()

    # ATR(atr_period) causal
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Día de la semana (0 = lunes)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Marca la primera barra de cada semana operativa: cambio de semana ISO
    iso_week = pd.Series(df.index.isocalendar().week.values, index=df.index)
    iso_year = pd.Series(df.index.isocalendar().year.values, index=df.index)
    week_id = iso_year.astype(str) + "_" + iso_week.astype(str)
    is_new_week = week_id.ne(week_id.shift(1)) & week_id.shift(1).notna()
    is_monday_first_bar = is_new_week & (dow == 0)

    # Posición del cierre de la barra anterior dentro del rango de "su" semana
    # (rango acumulado desde el inicio de esa semana hasta esa barra, causal)
    week_high = high.groupby(week_id).cummax()
    week_low = low.groupby(week_id).cummin()
    week_range = (week_high - week_low).replace(0, np.nan)
    close_pos_in_week = (close - week_low) / week_range

    # Posición del cierre de la última barra ANTES de la semana actual
    # (es decir, el cierre previo a la barra de reapertura del lunes)
    prev_bar_close_pos = close_pos_in_week.shift(1)

    out = pd.DataFrame({
        "sma": sma,
        "atr": atr,
        "is_monday_first_bar": is_monday_first_bar.astype(float),
        "close_pos_in_week": close_pos_in_week,
        "prev_bar_close_pos": prev_bar_close_pos,
    }, index=df.index)
    return out


def generate_signals(df, hold_bars, atr_period, atr_mult, sma_period, decile_thresh):
    close = df["close"]
    ind = indicators(df, hold_bars, atr_period, atr_mult, sma_period, decile_thresh)

    sma = ind["sma"]
    atr = ind["atr"]
    is_monday_first_bar = ind["is_monday_first_bar"].astype(bool)
    prev_bar_close_pos = ind["prev_bar_close_pos"]

    valid = sma.notna() & atr.notna() & prev_bar_close_pos.notna()

    entries = (
        is_monday_first_bar
        & (prev_bar_close_pos < decile_thresh)
        & (close > sma)
        & valid
    ).fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)

    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    for i in entry_idx:
        entry_price = close_arr[i]
        entry_atr = atr_arr[i]
        if np.isnan(entry_atr):
            continue
        stop_level = entry_price - atr_mult * entry_atr
        time_exit = min(i + hold_bars, n - 1)

        exit_i = time_exit
        # Busca si el precio toca el stop antes del exit por tiempo
        for j in range(i + 1, time_exit + 1):
            if close_arr[j] <= stop_level:
                exit_i = j
                break

        exits.iloc[exit_i] = True

    # Evitar que una entrada coincida en la misma barra con una salida pendiente
    exits = exits & ~entries

    return entries, exits