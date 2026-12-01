import pandas as pd
import numpy as np

PARAM_SPACE = {
    "u_debil": (0.002, 0.03, "float"),   # caida minima del lunes (en fraccion) para considerarlo "lunes debil"
    "n_largo": (20, 200, "int"),          # ventana de la media de tendencia sobre el cierre
    "hold_bars": (3, 30, "int"),          # barras de 4h maximas en la posicion (~0.5 a 5 dias)
    "atr_mult": (0.1, 1.0, "float"),      # multiplicador de ATR(14) para el stop bajo el low del lunes
}


def _monday_week_stats(df):
    """Calcula, sin usar informacion futura, el open/close/low del lunes de cada
    semana y los propaga (ffill) a partir del primer bar posterior al lunes.
    Los bars del propio lunes quedan en NaN para evitar cualquier fuga de datos
    dentro de esa misma sesion."""
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    monday_mask = dow == 0

    # Identifica bloques semanales que arrancan en cada lunes (usa solo pasado:
    # comparar con el bar anterior via shift(1), nunca shift(-1)).
    new_monday_start = monday_mask & (~monday_mask.shift(1, fill_value=False))
    monday_block_id = new_monday_start.cumsum()

    monday_blocks = monday_block_id[monday_mask]
    open_first = df.loc[monday_mask, "open"].groupby(monday_blocks).transform("first")
    close_last = df.loc[monday_mask, "close"].groupby(monday_blocks).transform("last")
    low_min = df.loc[monday_mask, "low"].groupby(monday_blocks).transform("min")

    open_full = open_first.reindex(df.index).ffill()
    close_full = close_last.reindex(df.index).ffill()
    low_full = low_min.reindex(df.index).ffill()

    # Mascara: dentro del propio lunes no se conoce aun el cierre/low final del dia.
    monday_open = open_full.where(~monday_mask)
    monday_close = close_full.where(~monday_mask)
    monday_low = low_full.where(~monday_mask)

    return monday_open, monday_close, monday_low, dow


def indicators(df, u_debil, n_largo, hold_bars, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    monday_open, monday_close, monday_low, dow = _monday_week_stats(df)

    ret_lunes = monday_close / monday_open - 1.0

    # Primer bar del martes: transicion desde un dia distinto de martes.
    prev_dow = dow.shift(1)
    first_tuesday = (dow == 1) & (prev_dow != 1)

    # Media de tendencia evaluada hasta el bar anterior (cierre del lunes incluido,
    # nunca el cierre del propio bar de entrada).
    trend_ma = close.rolling(n_largo, min_periods=n_largo).mean().shift(1)

    # ATR(14) causal estandar.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    cond_weak = ret_lunes < -u_debil
    cond_trend = monday_close > trend_ma
    entry_signal = (first_tuesday & cond_weak & cond_trend).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["ret_lunes"] = ret_lunes
    out["monday_open"] = monday_open
    out["monday_close"] = monday_close
    out["monday_low"] = monday_low
    out["trend_ma"] = trend_ma
    out["atr14"] = atr14
    out["first_tuesday"] = first_tuesday.astype(float)
    out["entry_signal"] = entry_signal.astype(float)
    return out


def generate_signals(df, u_debil, n_largo, hold_bars, atr_mult):
    ind = indicators(df, u_debil, n_largo, hold_bars, atr_mult)

    close_vals = df["close"].values
    entry_sig_vals = ind["entry_signal"].fillna(0.0).astype(bool).values
    monday_open_vals = ind["monday_open"].values
    monday_low_vals = ind["monday_low"].values
    atr_vals = ind["atr14"].values

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    entry_monday_open = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            price = close_vals[i]
            hit_target = price > entry_monday_open
            hit_stop = price < stop_level
            hit_time = bars_in_trade >= hold_bars
            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
        else:
            if (
                entry_sig_vals[i]
                and not np.isnan(monday_open_vals[i])
                and not np.isnan(monday_low_vals[i])
                and not np.isnan(atr_vals[i])
            ):
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
                entry_monday_open = monday_open_vals[i]
                stop_level = monday_low_vals[i] - atr_mult * atr_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits