import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_gap": (0.3, 2.5, "float"),
    "umbral_us": (0.0, 2.5, "float"),
    "hold_bars": (1, 8, "int"),
    "sl_atr": (0.5, 3.0, "float"),
}


def _daily_key(index):
    return pd.Series(index.date, index=index)


def _first_bar_of_day_mask(index):
    day = _daily_key(index)
    return day.ne(day.shift(1)).fillna(True)


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df_a, df_b, atr_n, k_gap, umbral_us, hold_bars, sl_atr):
    idx = df_a.index

    is_first = _first_bar_of_day_mask(idx)

    atr_a = _atr(df_a, atr_n)

    # último cierre del día natural anterior de gdaxi, disponible en la
    # primera barra del nuevo día
    prev_day_close_a = df_a["close"].shift(1).where(is_first).ffill()
    gap_ret_a = (df_a["close"] - prev_day_close_a) / prev_day_close_a

    # sp500: retorno desde el cierre europeo del día anterior (aproximado
    # por el cierre de sp500 alineado a la última barra de gdaxi del día
    # natural anterior) hasta el instante de la primera barra europea actual
    prev_day_close_b = df_b["close"].shift(1).where(is_first).ffill()
    ret_b = (df_b["close"] - prev_day_close_b) / prev_day_close_b
    std_b = ret_b.rolling(atr_n, min_periods=atr_n).std()

    out = pd.DataFrame(index=idx)
    out["is_first_bar"] = is_first
    out["atr_a"] = atr_a
    out["gap_ret_a"] = gap_ret_a
    out["gap_atr_units"] = gap_ret_a * prev_day_close_a / atr_a.replace(0, np.nan)
    out["ret_b"] = ret_b
    out["std_b"] = std_b
    out["ret_b_z"] = ret_b / std_b.replace(0, np.nan)
    return out


def generate_signals(df_a, df_b, atr_n, k_gap, umbral_us, hold_bars, sl_atr):
    ind = indicators(df_a, df_b, atr_n, k_gap, umbral_us, hold_bars, sl_atr)
    idx = df_a.index
    n = len(idx)

    is_first = ind["is_first_bar"]
    gap_material = ind["gap_atr_units"] <= -k_gap
    us_not_crashed = ind["ret_b_z"] > -umbral_us

    entry_cond = (is_first & gap_material & us_not_crashed).fillna(False)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    low = df_a["low"].to_numpy()
    close = df_a["close"].to_numpy()
    atr_vals = ind["atr_a"].to_numpy()
    entry_flags = entry_cond.to_numpy()

    in_pos = False
    entry_i = -1
    stop_level = np.nan

    for i in range(n):
        if in_pos:
            bars_held = i - entry_i
            hit_stop = low[i] < stop_level
            time_exit = bars_held >= hold_bars
            if hit_stop or time_exit:
                salidas_largo.iloc[i] = True
                in_pos = False
                entry_i = -1
                stop_level = np.nan

        if (not in_pos) and entry_flags[i] and not np.isnan(atr_vals[i]):
            entradas_largo.iloc[i] = True
            in_pos = True
            entry_i = i
            stop_level = low[i] - sl_atr * atr_vals[i]

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto