import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_min": (0.002, 0.03, "float"),   # caida minima acumulada desde el cierre del viernes previo (semana debil)
    "ma_n": (5, 60, "int"),              # ventana de la media movil de referencia
    "hold_bars": (3, 30, "int"),         # barras de 4h que se mantiene la posicion
    "tp_atr": (0.5, 5.0, "float"),       # multiplo de ATR(14) usado como objetivo de beneficio
}


def _last_bar_of_day_mask(df):
    # Marca True en la ultima barra de 4h de cada dia calendario.
    # Se apoya solo en la grilla de timestamps (conocida de antemano), nunca
    # en precios futuros: no usa shift(-n) ni datos de OHLCV posteriores.
    ts = df.index.to_series()
    day_key = df.index.normalize()
    max_ts_per_day = ts.groupby(day_key).transform("max")
    return ts.values == max_ts_per_day.values


def indicators(df, ret_min, ma_n, hold_bars, tp_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    is_last_bar_of_day = pd.Series(_last_bar_of_day_mask(df), index=df.index)
    weekday = pd.Series(df.index.dayofweek, index=df.index)  # lunes=0 ... viernes=4

    is_thursday_close = is_last_bar_of_day & (weekday == 3)
    is_friday_close = is_last_bar_of_day & (weekday == 4)

    # Ancla: ultimo cierre conocido del viernes previo, propagado hacia
    # adelante solo con datos ya observados (ffill, nunca bfill).
    friday_anchor_close = close.where(is_friday_close).ffill()
    weekly_ret = close / friday_anchor_close - 1.0

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = true_range.rolling(window=14, min_periods=14).mean()

    # Nivel de objetivo de referencia (continuo) usando tp_atr, informativo:
    # cuanto tendria que subir el precio desde el cierre actual segun el ATR.
    target_level = close + tp_atr * atr14

    out = pd.DataFrame(index=df.index)
    out["weekly_ret_since_friday"] = weekly_ret
    out["ma"] = ma
    out["atr14"] = atr14
    out["target_level"] = target_level
    out["is_thursday_close"] = is_thursday_close.astype(float)
    out["hold_bars_param"] = float(hold_bars)  # expuesto para trazabilidad del parametro
    return out


def generate_signals(df, ret_min, ma_n, hold_bars, tp_atr):
    ind = indicators(df, ret_min, ma_n, hold_bars, tp_atr)

    close = df["close"]
    weekly_ret = ind["weekly_ret_since_friday"]
    ma = ind["ma"]
    atr14 = ind["atr14"]
    is_thursday_close = ind["is_thursday_close"] > 0.5

    weak_week = weekly_ret < -ret_min
    below_ma = close < ma
    raw_entry = (is_thursday_close & weak_week & below_ma).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = atr14.values
    entry_signal_vals = raw_entry.values

    in_position = False
    bars_in_trade = 0
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            price_move = close_vals[i] - entry_price
            hit_target = (not np.isnan(entry_atr)) and (
                price_move >= tp_atr * entry_atr
            )
            time_exit = bars_in_trade >= hold_bars

            if hit_target or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_price = np.nan
                entry_atr = np.nan
            continue

        if entry_signal_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]

    return entries, exits