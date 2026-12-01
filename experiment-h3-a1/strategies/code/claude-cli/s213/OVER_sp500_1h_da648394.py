import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (50, 300, "int"),
    "ret_floor": (0.005, 0.05, "float"),
    "ret_cap": (0.005, 0.05, "float"),
    "hold_bars": (1, 8, "int"),
}

# Hora (del timestamp de inicio de barra) de la última barra horaria de la
# sesión de contado del S&P500 (sesión 09:30-16:00, barra 15:00-16:00).
# Es un hecho de calendario leído directamente del propio timestamp de la
# barra actual, no un dato futuro.
CLOSE_HOUR = 15


def indicators(df, trend_n, ret_floor, ret_cap, hold_bars):
    close = df["close"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    day_id = pd.Series(pd.factorize(df.index.date)[0], index=df.index)
    is_first_bar_of_day = (day_id != day_id.shift(1))
    is_close_bar = pd.Series(df.index.hour == CLOSE_HOUR, index=df.index)

    # Cierre de cada sesión (dato ya materializado) y su valor de la sesión
    # previa, obtenido con shift(1) hacia atrás -> nunca información futura.
    daily_close = close.groupby(df.index.date).last()
    daily_close.index = pd.to_datetime(daily_close.index)
    prev_session_close = daily_close.shift(1)

    date_key = pd.to_datetime(df.index.date)
    prev_close_mapped = pd.Series(date_key.map(prev_session_close), index=df.index)

    session_return = (close - prev_close_mapped) / prev_close_mapped

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["trend_gap"] = close - sma_trend
    out["prev_session_close"] = prev_close_mapped
    out["session_return"] = session_return
    out["is_close_bar"] = is_close_bar.astype(float)
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    return out


def generate_signals(df, trend_n, ret_floor, ret_cap, hold_bars):
    ind = indicators(df, trend_n, ret_floor, ret_cap, hold_bars)

    trend_ok = df["close"] > ind["sma_trend"]
    ret_ok = (ind["session_return"] > -ret_floor) & (ind["session_return"] < ret_cap)
    is_close_bar = ind["is_close_bar"] > 0.5
    is_first_bar_of_day = ind["is_first_bar_of_day"] > 0.5

    raw_entry = (
        is_close_bar
        & trend_ok
        & ret_ok
        & ind["sma_trend"].notna()
        & ind["prev_session_close"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    positions = np.arange(n)
    first_bar_positions = positions[is_first_bar_of_day.values]
    entry_positions = positions[raw_entry.values]

    if entry_positions.size > 0 and first_bar_positions.size > 0:
        # Para cada barra de cierre válida, la barra de apertura de la
        # sesión siguiente es la primera "is_first_bar_of_day" posterior.
        idx = np.searchsorted(first_bar_positions, entry_positions + 1, side="left")
        valid = idx < first_bar_positions.size

        valid_entries = entry_positions[valid]
        open_pos = first_bar_positions[idx[valid]]
        exit_pos = np.minimum(open_pos + hold_bars - 1, n - 1)

        entries.iloc[valid_entries] = True
        exits.iloc[exit_pos] = True

    return entries, exits