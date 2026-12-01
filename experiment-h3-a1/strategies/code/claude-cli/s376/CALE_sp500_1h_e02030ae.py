import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (9, 15, "int"),
    "prev_cap": (0.5, 4.0, "float"),
    "hold_bars": (3, 40, "int"),
    "tp_atr": (0.5, 4.0, "float"),
}


def _prev_session_return(df):
    # Retorno de la sesión previa (cierre a cierre de día calendario), usando
    # solo barras ya cerradas. Se calcula el cierre diario con el último
    # cierre horario de cada día y se propaga hacia adelante sin usar datos
    # futuros (merge_asof-like mediante reindex con ffill).
    daily_close = df["close"].groupby(df.index.normalize()).last()
    daily_ret = daily_close.pct_change() * 100.0
    # Mapear cada barra intradía al retorno de la sesión diaria ANTERIOR a su día.
    day_of_bar = df.index.normalize()
    # shift(1) sobre la serie diaria da el retorno de la sesión previa a la actual.
    prev_ret_by_day = daily_ret.shift(1)
    mapped = day_of_bar.map(prev_ret_by_day)
    return pd.Series(mapped, index=df.index)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, entry_hour, prev_cap, hold_bars, tp_atr):
    prev_session_ret = _prev_session_return(df)
    tr = _true_range(df)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["prev_session_ret"] = prev_session_ret
    out["atr14"] = atr14
    out["hour"] = df.index.hour
    out["weekday"] = df.index.weekday
    return out


def generate_signals(df, entry_hour, prev_cap, hold_bars, tp_atr):
    ind = indicators(df, entry_hour, prev_cap, hold_bars, tp_atr)

    entry_days = {0, 1}  # lunes y martes: ventana típica de reposición semanal

    hour = ind["hour"]
    weekday = ind["weekday"]
    prev_ret = ind["prev_session_ret"]
    atr14 = ind["atr14"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid_setup = (
        weekday.isin(entry_days)
        & (hour == entry_hour)
        & prev_ret.notna()
        & (prev_ret < prev_cap)
        & atr14.notna()
    )

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    idx_positions = np.arange(n)
    valid_arr = valid_setup.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr14.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            tp_level = entry_price + tp_atr * entry_atr
            hit_tp = close_arr[i] >= tp_level
            hit_time = bars_held >= hold_bars
            if hit_tp or hit_time:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and valid_arr[i]:
            entries_arr[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits