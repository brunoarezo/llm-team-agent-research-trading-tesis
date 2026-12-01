import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "act_win": (20, 120, "int"),
    "vol_pct": (10.0, 40.0, "float"),
    "ret_bars": (3, 20, "int"),
    "hold_max": (5, 40, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, act_win, vol_pct, ret_bars, hold_max, stop_atr):
    volume = df["volume"]

    # Percentil móvil del volumen (percentil vol_pct dentro de act_win barras, sin mirar al futuro)
    vol_percentile_level = volume.rolling(act_win, min_periods=act_win).apply(
        lambda x: np.percentile(x, vol_pct), raw=True
    )

    # Mediana móvil del volumen (referencia de normalización de actividad para la salida)
    vol_median_level = volume.rolling(act_win, min_periods=act_win).median()

    # Retorno acumulado de las últimas ret_bars barras (cerradas)
    cum_return = df["close"] / df["close"].shift(ret_bars) - 1.0

    # ATR(14) clásico, con máximo cierre previo (sin adelantar información)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["volume"] = volume
    out["vol_percentile_level"] = vol_percentile_level
    out["vol_median_level"] = vol_median_level
    out["cum_return"] = cum_return
    out["atr14"] = atr14
    return out


def generate_signals(df, act_win, vol_pct, ret_bars, hold_max, stop_atr):
    ind = indicators(df, act_win, vol_pct, ret_bars, hold_max, stop_atr)

    low_activity = ind["volume"] < ind["vol_percentile_level"]
    drifted_down = ind["cum_return"] < 0.0

    entries = (low_activity & drifted_down).fillna(False)

    activity_recovered = ind["volume"] > ind["vol_median_level"]

    n = len(df)
    entries_arr = entries.to_numpy()
    activity_recovered_arr = activity_recovered.fillna(False).to_numpy()
    close = df["close"].to_numpy(dtype=float)
    atr_arr = ind["atr14"].to_numpy(dtype=float)

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = False

            if activity_recovered_arr[i]:
                exit_now = True

            if bars_in_trade >= hold_max:
                exit_now = True

            if not math.isnan(stop_price) and close[i] <= stop_price:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                entry_price = np.nan
                stop_price = np.nan

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_trade = 0
            entry_price = close[i]
            atr_val = atr_arr[i]
            if not math.isnan(atr_val):
                stop_price = entry_price - stop_atr * atr_val
            else:
                stop_price = np.nan

    entries_final = pd.Series(entries_arr, index=df.index)
    exits_final = pd.Series(exits_arr, index=df.index)
    return entries_final, exits_final