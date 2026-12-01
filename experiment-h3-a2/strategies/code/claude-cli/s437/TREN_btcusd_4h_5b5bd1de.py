import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_bars": (15, 150, "int"),
    "giveback_frac": (0.1, 0.7, "float"),
    "floor_bps": (50.0, 800.0, "float"),
    "confirm_bars": (1, 6, "int"),
}


def _simulate(df, ma_bars, giveback_frac, floor_bps, confirm_bars):
    """
    Recorre las barras una sola vez, de forma causal (solo usa información
    disponible en la barra i o anteriores), manteniendo el estado de la
    posición: precio de entrada, excursión máxima favorable (mfe) acumulada
    desde la entrada, y el contador de cierres consecutivos por debajo de la
    SMA. Devuelve tanto las señales como las series continuas intermedias.
    """
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    sma = df["close"].rolling(window=ma_bars, min_periods=ma_bars).mean().to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    mfe_arr = np.full(n, np.nan)
    threshold_arr = np.full(n, np.nan)
    below_count_arr = np.zeros(n, dtype=float)

    in_pos = False
    entry_price = np.nan
    cur_mfe = 0.0
    cur_below = 0

    for i in range(n):
        s = sma[i]
        c = close[i]
        h = high[i]

        if not in_pos:
            if not np.isnan(s) and c > s:
                in_pos = True
                entry_price = c
                # excursión favorable ya observable dentro de la propia barra de entrada
                cur_mfe = max(0.0, (h / entry_price) - 1.0)
                cur_below = 0
                entries[i] = True
                mfe_arr[i] = cur_mfe
                threshold_arr[i] = entry_price * (
                    1.0 + cur_mfe * (1.0 - giveback_frac) - floor_bps / 10000.0
                )
            below_count_arr[i] = 0.0
        else:
            fav = (h / entry_price) - 1.0
            if fav > cur_mfe:
                cur_mfe = fav
            thr = entry_price * (
                1.0 + cur_mfe * (1.0 - giveback_frac) - floor_bps / 10000.0
            )
            mfe_arr[i] = cur_mfe
            threshold_arr[i] = thr

            if not np.isnan(s) and c < s:
                cur_below += 1
            else:
                cur_below = 0
            below_count_arr[i] = float(cur_below)

            exit_now = (c < thr) or (cur_below >= confirm_bars)
            if exit_now:
                exits[i] = True
                in_pos = False
                entry_price = np.nan
                cur_mfe = 0.0
                cur_below = 0

    return entries, exits, sma, mfe_arr, threshold_arr, below_count_arr


def indicators(df, ma_bars, giveback_frac, floor_bps, confirm_bars):
    _, _, sma, mfe_arr, threshold_arr, below_count_arr = _simulate(
        df, ma_bars, giveback_frac, floor_bps, confirm_bars
    )
    return pd.DataFrame(
        {
            "sma": sma,
            "mfe": mfe_arr,
            "exit_threshold": threshold_arr,
            "below_sma_streak": below_count_arr,
        },
        index=df.index,
    )


def generate_signals(df, ma_bars, giveback_frac, floor_bps, confirm_bars):
    entries, exits, _, _, _, _ = _simulate(
        df, ma_bars, giveback_frac, floor_bps, confirm_bars
    )
    entries_s = pd.Series(entries, index=df.index, dtype=bool)
    exits_s = pd.Series(exits, index=df.index, dtype=bool)
    return entries_s, exits_s