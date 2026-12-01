import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.1, 1.5, "float"),   # múltiplo del ATR% para exigir caída del viernes
    "n_atr": (5, 40, "int"),             # sesiones para el ATR aproximado (rango medio diario)
    "hold_bars": (1, 6, "int"),          # barras tras la apertura del lunes hasta salida programada
    "stop_atr": (0.5, 4.0, "float"),     # múltiplo del ATR aproximado para el stop
}


def _daily_helpers(df):
    idx = df.index
    dates = pd.Series(idx.date, index=idx)

    first_close = df.groupby(dates)["close"].transform("first")
    bar_count_in_day = df.groupby(dates).cumcount() + 1
    total_bars_in_day = df.groupby(dates)["close"].transform("size")
    is_last_bar_of_day = bar_count_in_day == total_bars_in_day

    iso = idx.isocalendar()
    week_id = pd.Series(
        iso["year"].astype(str).values + "-" + iso["week"].astype(str).values,
        index=idx,
    )
    last_date_of_week = dates.groupby(week_id).transform("max")
    is_last_session_of_week = dates.values == last_date_of_week.values
    is_last_session_of_week = pd.Series(is_last_session_of_week, index=idx)

    daily_range_by_date = (
        df.groupby(dates).apply(lambda g: g["high"].max() - g["low"].min()).sort_index()
    )

    return dates, first_close, bar_count_in_day, is_last_bar_of_day, is_last_session_of_week, daily_range_by_date


def indicators(df, umbral_ret, n_atr, hold_bars, stop_atr):
    (
        dates,
        first_close,
        bar_count_in_day,
        is_last_bar_of_day,
        is_last_session_of_week,
        daily_range_by_date,
    ) = _daily_helpers(df)

    prev_close = df["close"].shift(1)

    # Retorno de la sesión del viernes, materializado hasta la barra previa a la actual
    friday_ret = (prev_close - first_close) / first_close
    friday_ret = friday_ret.where(bar_count_in_day > 1)

    # ATR aproximado: media móvil del rango diario de las n_atr sesiones PREVIAS (shift 1 día)
    atr_by_date = daily_range_by_date.rolling(n_atr, min_periods=n_atr).mean().shift(1)
    atr_proxy = dates.map(atr_by_date)

    atr_pct = atr_proxy / df["close"]
    threshold = umbral_ret * atr_pct

    out = pd.DataFrame(index=df.index)
    out["friday_ret"] = friday_ret
    out["atr_proxy"] = atr_proxy
    out["atr_pct"] = atr_pct
    out["threshold"] = threshold
    out["is_last_bar_of_day"] = is_last_bar_of_day.astype(float)
    out["is_last_session_of_week"] = is_last_session_of_week.astype(float)
    return out


def generate_signals(df, umbral_ret, n_atr, hold_bars, stop_atr):
    ind = indicators(df, umbral_ret, n_atr, hold_bars, stop_atr)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    candidate = (ind["is_last_session_of_week"] > 0.5) & (ind["is_last_bar_of_day"] > 0.5)
    cond = (
        candidate
        & ind["threshold"].notna()
        & (ind["friday_ret"] < 0)
        & ((-ind["friday_ret"]) > ind["threshold"])
    )

    entry_positions = np.where(cond.values)[0]
    close = df["close"].values
    low = df["low"].values
    atr_proxy = ind["atr_proxy"].values

    for pos in entry_positions:
        if pos + 1 > n - 1:
            continue  # no hay barra siguiente (fin de la serie)

        entries.iloc[pos] = True
        entry_price = close[pos]
        atr_at_entry = atr_proxy[pos]

        if np.isnan(atr_at_entry):
            stop_price = -np.inf
        else:
            stop_price = entry_price - stop_atr * atr_at_entry

        window_start = pos + 1
        window_end = min(pos + 1 + hold_bars, n - 1)

        exit_pos = window_end
        for j in range(window_start, window_end + 1):
            if low[j] <= stop_price:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits