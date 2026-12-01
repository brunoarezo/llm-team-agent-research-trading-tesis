import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_max": (0.0, 0.15, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 5.0, "float"),
    "atr_period": (5, 30, "int"),
}


def indicators(df, ret_max, hold_bars, stop_atr, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True Range / ATR(atr_period) -- solo usa datos pasados (shift(1))
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    idx = df.index
    dow = idx.dayofweek
    # Lunes calendario de la semana de cada barra (fresh DatetimeIndex, no es vista de df)
    week_start = idx.normalize() - pd.to_timedelta(dow, unit="D")
    week_start_s = pd.Series(week_start, index=idx)

    # Cierre de la última barra de cada semana ya transcurrida (agregación causal por grupo)
    weekly_close = close.groupby(week_start_s).last()
    weekly_ret = weekly_close.pct_change()
    # Retorno de la semana previa respecto a la anterior a esa (ya materializado
    # al empezar la semana actual): shift(1) sobre la serie semanal, no sobre barras futuras.
    prev_week_ret_by_week = weekly_ret.shift(1)
    prev_week_return = week_start_s.map(prev_week_ret_by_week)

    # Primera barra observada de cada semana (Monday real o primer día hábil disponible)
    is_new_week_bar = week_start_s.ne(week_start_s.shift(1))

    out = pd.DataFrame(
        {
            "atr": atr,
            "prev_week_return": prev_week_return,
            "is_week_start": is_new_week_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ret_max, hold_bars, stop_atr, atr_period):
    ind = indicators(df, ret_max, hold_bars, stop_atr, atr_period)

    close = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    is_week_start_vals = ind["is_week_start"].to_numpy() > 0.5
    prev_week_ret_vals = ind["prev_week_return"].to_numpy()

    n = len(df)
    # Arrays nuevos y con permiso de escritura (nunca se mutan vistas de pandas/numpy existentes)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            loss = entry_price - close[i]
            stop_hit = (not np.isnan(entry_atr)) and entry_atr > 0.0 and loss > stop_atr * entry_atr
            time_hit = bars_in_trade >= hold_bars
            if stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
        else:
            cond_week = bool(is_week_start_vals[i])
            ret_ok = (not np.isnan(prev_week_ret_vals[i])) and prev_week_ret_vals[i] < ret_max
            atr_ok = not np.isnan(atr_vals[i])
            if cond_week and ret_ok and atr_ok:
                entries_arr[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr_vals[i]
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits