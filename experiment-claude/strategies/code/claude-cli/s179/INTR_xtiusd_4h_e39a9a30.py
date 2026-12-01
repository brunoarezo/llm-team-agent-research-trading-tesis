import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_deb": (2, 10, "int"),
    "ma_n": (10, 40, "int"),
    "hold_bars": (2, 8, "int"),
    "tp_atr": (1.0, 4.0, "float"),
    "sl_atr": (0.5, 3.0, "float"),
}


def indicators(df, n_deb, ma_n, hold_bars, tp_atr, sl_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_n = close.pct_change(n_deb)
    ma = close.rolling(ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    idx = df.index
    dow = idx.dayofweek  # 0=lunes ... 3=jueves, 4=viernes
    hour = idx.hour

    in_window = pd.Series(
        np.isin(dow, [3, 4]) & (hour >= 8) & (hour <= 20), index=idx
    )
    is_friday = pd.Series(dow == 4, index=idx)

    out = pd.DataFrame(
        {
            "ret_n": ret_n,
            "ma": ma,
            "atr": atr,
            "in_window": in_window,
            "is_friday": is_friday,
        },
        index=idx,
    )
    return out


def generate_signals(df, n_deb, ma_n, hold_bars, tp_atr, sl_atr):
    close = df["close"]
    ind = indicators(df, n_deb, ma_n, hold_bars, tp_atr, sl_atr)

    debilidad_previa = ind["ret_n"] < 0
    bajo_media = close < ind["ma"]

    setup = ind["in_window"] & debilidad_previa & bajo_media
    # La entrada se ejecuta en la apertura de la barra siguiente al cierre
    # que cumple la condición: la señal de entrada se marca en la barra
    # de la condición, y el motor de backtest la traduce a ejecución en
    # la siguiente apertura.
    entries = setup.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    atr = ind["atr"]
    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    close_vals = close.values
    atr_vals = atr.values
    is_friday_vals = ind["is_friday"].values
    in_window_vals = ind["in_window"].values
    entries_vals = entries.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            price = close_vals[i]
            a = atr_vals[i]
            hit_tp = (not np.isnan(a)) and price >= entry_price + tp_atr * a
            hit_sl = (not np.isnan(a)) and price <= entry_price - sl_atr * a
            time_exit = bars_in_trade >= hold_bars
            friday_close = bool(is_friday_vals[i]) and bool(in_window_vals[i]) and (
                i == n - 1 or not (is_friday_vals[i + 1] if i + 1 < n else False) or True
            )
            # Cierre obligatorio en la última barra del viernes dentro de la ventana:
            # si es viernes y ventana activa, y la siguiente barra ya no cumple
            # viernes+ventana (o no existe), forzamos salida.
            is_last_friday_window_bar = False
            if bool(is_friday_vals[i]) and bool(in_window_vals[i]):
                if i == n - 1:
                    is_last_friday_window_bar = True
                else:
                    nxt_ok = bool(is_friday_vals[i + 1]) and bool(in_window_vals[i + 1])
                    if not nxt_ok:
                        is_last_friday_window_bar = True

            if hit_tp or hit_sl or time_exit or is_last_friday_window_bar:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
        else:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits