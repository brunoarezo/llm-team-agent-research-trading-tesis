import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "hold_bars": (3, 9, "int"),
    "atr_n": (7, 30, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, ma_n, hold_bars, atr_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    weekday = df.index.weekday  # 0=lunes ... 2=miércoles ... 3=jueves
    is_wednesday = pd.Series(weekday == 2, index=df.index)
    is_first_bar_of_day = pd.Series(
        df.index.to_series().dt.date.values != df.index.to_series().dt.date.shift(1).values,
        index=df.index,
    )

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["is_wednesday"] = is_wednesday
    out["is_first_bar_of_day"] = is_first_bar_of_day
    out["close_above_sma"] = close > sma
    return out


def generate_signals(df, ma_n, hold_bars, atr_n, stop_atr):
    close = df["close"]
    ind = indicators(df, ma_n, hold_bars, atr_n, stop_atr)

    weekday = df.index.weekday
    date_series = df.index.to_series()
    is_first_bar_of_day = date_series.dt.date.values != date_series.dt.date.shift(1).values
    is_first_bar_of_day = pd.Series(is_first_bar_of_day, index=df.index)

    prev_close = close.shift(1)
    prev_weekday = pd.Series(weekday, index=df.index).shift(1)

    # Filtro: el cierre de la última barra del martes (weekday==1) por encima de la SMA.
    # Se evalúa sobre el valor de sma calculado con datos hasta esa barra (ya cerrada),
    # y se traslada (shift 1) a la barra de entrada del miércoles.
    tuesday_close_above_sma = (prev_weekday == 1) & (prev_close > ind["sma"].shift(1))

    entry_condition = (
        (weekday == 2)
        & is_first_bar_of_day
        & tuesday_close_above_sma
    )
    entries = entry_condition.fillna(False)

    entries = entries.reindex(df.index, fill_value=False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    atr = ind["atr"]
    entry_idx_positions = np.flatnonzero(entries.values)

    for pos in entry_idx_positions:
        entry_price = close.iloc[pos]
        entry_atr = atr.iloc[pos]
        stop_level = entry_price - stop_atr * entry_atr if not np.isnan(entry_atr) else -np.inf

        target_pos = pos + hold_bars
        exit_pos = None

        # Buscar salida por stop en las barras posteriores a la entrada,
        # antes o en el límite de hold_bars.
        scan_end = min(target_pos, n - 1)
        for j in range(pos + 1, scan_end + 1):
            if close.iloc[j] <= stop_level:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = min(target_pos, n - 1)

        exits.iloc[exit_pos] = True

    return entries, exits