import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_trend": (0.3, 2.5, "float"),
    "n_ma": (5, 40, "int"),
    "k_vol": (1.2, 3.5, "float"),
    "vol_lookback": (10, 60, "int"),
    "k_stop": (1.0, 4.0, "float"),
}


def _session_bar_index(df):
    """Índice de barra dentro de cada sesión (0 = primera barra del día)."""
    day = pd.Series(df.index.date, index=df.index)
    return day.groupby(day).cumcount()


def _atr(df, n=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=n, min_periods=n).mean()


def indicators(df, k_trend, n_ma, k_vol, vol_lookback, k_stop):
    day = pd.Series(df.index.date, index=df.index)
    bar_idx = _session_bar_index(df)

    atr30 = _atr(df, 14)
    ma = df["close"].rolling(window=n_ma, min_periods=n_ma).mean()

    first_open = df.groupby(day)["open"].transform("first")
    session_ret = df["close"] - first_open

    running_high = df.groupby(day)["high"].cummax()
    running_low = df.groupby(day)["low"].cummin()
    realized_range = running_high - running_low

    # mediana histórica del rango final de sesión (dato de sesiones YA CERRADAS,
    # nunca de la sesión en curso) para comparar el rango parcial de hoy.
    daily_final_range = (
        df.groupby(day).apply(lambda g: g["high"].max() - g["low"].min())
    )
    daily_final_range.index = pd.to_datetime(daily_final_range.index)
    median_range_hist = daily_final_range.shift(1).rolling(
        window=vol_lookback, min_periods=max(3, vol_lookback // 3)
    ).median()
    # mapear la mediana histórica (por día) a cada barra intradía de ese día
    day_dt = pd.to_datetime(day.values)
    median_range_per_bar = pd.Series(
        median_range_hist.reindex(day_dt).values, index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["atr30"] = atr30
    out["ma"] = ma
    out["bar_idx"] = bar_idx
    out["session_ret"] = session_ret
    out["session_ret_atr"] = session_ret / atr30
    out["realized_range"] = realized_range
    out["median_range_hist"] = median_range_per_bar
    out["range_ratio"] = realized_range / median_range_per_bar
    out["above_ma"] = df["close"] > ma
    return out


def generate_signals(df, k_trend, n_ma, k_vol, vol_lookback, k_stop):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ind = indicators(df, k_trend, n_ma, k_vol, vol_lookback, k_stop)
    day = pd.Series(df.index.date, index=df.index)

    bars_per_day = df.groupby(day).size()
    # barra de decisión T: penúltima-antepenúltima zona de la tarde -> aquí
    # usamos "3 barras antes del cierre" como aproximación genérica de
    # 2-3 horas antes del cierre en un timeframe de 30min (6 barras = 3h).
    decision_offset_from_end = 5  # ~2.5h antes del cierre en barras de 30min
    last_bar_of_day = df.groupby(day).apply(lambda g: g.index[-1])
    decision_bar_of_day = df.groupby(day).apply(
        lambda g: g.index[max(0, len(g) - 1 - decision_offset_from_end)]
    )

    last_bar_set = set(last_bar_of_day.values)
    decision_bar_set = set(decision_bar_of_day.values)

    is_decision_bar = pd.Series(df.index.isin(decision_bar_set), index=df.index)
    is_last_bar = pd.Series(df.index.isin(last_bar_set), index=df.index)

    trend_ok = ind["session_ret_atr"] > k_trend
    above_ma_ok = ind["above_ma"]
    vol_ok = ind["range_ratio"] <= k_vol
    vol_ok = vol_ok & ind["median_range_hist"].notna()

    entry_condition = is_decision_bar & trend_ok & above_ma_ok & vol_ok
    entries = entry_condition.fillna(False)

    # Salida: siempre en la última barra de la sesión, más stop anticipado
    # basado en ATR desde el precio de entrada (recorrido barra a barra,
    # sin usar información futura).
    close = df["close"].values
    entries_arr = entries.values
    atr_arr = ind["atr30"].values
    day_arr = day.values
    last_bar_arr = is_last_bar.values

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    current_day = None

    for i in range(n):
        if in_position:
            # cambio de sesión sin haber cerrado explícitamente: forzar cierre
            if day_arr[i] != current_day:
                exits_arr[i - 1] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                current_day = None
            else:
                stop_active = not np.isnan(entry_atr) and entry_atr > 0
                stop_hit = stop_active and (
                    close[i] <= entry_price - k_stop * entry_atr
                )
                if stop_hit or last_bar_arr[i]:
                    exits_arr[i] = True
                    in_position = False
                    entry_price = np.nan
                    entry_atr = np.nan
                    current_day = None

        if not in_position and entries_arr[i]:
            in_position = True
            entry_price = close[i]
            entry_atr = atr_arr[i]
            current_day = day_arr[i]

    # si quedó una posición abierta al final de la serie, cerrarla en la última barra
    if in_position:
        exits_arr[-1] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits