import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_semana": (0.3, 2.5, "float"),
    "n_vol_sem": (6, 26, "int"),
    "hold_barras": (3, 15, "int"),
    "objetivo_atr": (0.5, 4.0, "float"),
    "n_atr": (5, 30, "int"),
}


def _week_key(idx):
    # Clave entera creciente en el tiempo: year_iso*100 + week_iso
    iso = idx.isocalendar()
    return (iso["year"].astype(int) * 100 + iso["week"].astype(int)).values


def _weekly_prev_stats(df, n_vol_sem):
    """
    Construye, a nivel SEMANAL, el retorno de la semana anterior ya cerrada
    y la volatilidad de retornos semanales hasta esa semana anterior.
    Todo se desplaza (shift) una posición a nivel de semana ANTES de
    proyectarlo de vuelta sobre las barras intradía, de modo que ninguna
    barra de la semana en curso reciba información del cierre de su propia
    semana (evita el look-ahead detectado antes).
    """
    wk = _week_key(df.index)
    tmp = pd.DataFrame({"wk": wk, "close": df["close"].values}, index=df.index)

    # Cierre de cada semana (agregación por grupo, no mira el futuro de otras semanas)
    weekly_close = tmp.groupby("wk")["close"].last().sort_index()

    # Retorno de la semana W respecto a la semana W-1 (usa el cierre final de W)
    weekly_ret = weekly_close.pct_change()
    # Volatilidad de los retornos semanales usando solo semanas ya cerradas hasta W
    weekly_vol = weekly_ret.rolling(n_vol_sem, min_periods=n_vol_sem).std()

    # Desplazamos UNA semana a nivel semanal: lo que se conoce como "semana
    # anterior ya cerrada" en la semana W es weekly_ret/weekly_vol de W-1.
    weekly_ret_prev = weekly_ret.shift(1)
    weekly_vol_prev = weekly_vol.shift(1)

    wk_series = pd.Series(wk, index=df.index)
    ret_prev_bars = wk_series.map(weekly_ret_prev)
    vol_prev_bars = wk_series.map(weekly_vol_prev)
    return wk_series, ret_prev_bars, vol_prev_bars


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)  # barra anterior, no futura
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n_atr, min_periods=n_atr).mean()


def indicators(df, umbral_semana, n_vol_sem, hold_barras, objetivo_atr, n_atr):
    wk_series, weekly_ret_prev, weekly_vol_prev = _weekly_prev_stats(df, n_vol_sem)
    atr = _atr(df, n_atr)

    is_first_bar_of_week = (wk_series != wk_series.shift(1)).astype(float)
    if len(is_first_bar_of_week) > 0:
        is_first_bar_of_week.iloc[0] = 0.0  # sin semana previa con la que comparar

    umbral_ret = -umbral_semana * weekly_vol_prev

    out = pd.DataFrame(
        {
            "week_key": wk_series.astype(float),
            "is_first_bar_of_week": is_first_bar_of_week,
            "weekly_ret_prev": weekly_ret_prev,
            "weekly_vol_prev": weekly_vol_prev,
            "umbral_ret": umbral_ret,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_semana, n_vol_sem, hold_barras, objetivo_atr, n_atr):
    ind = indicators(df, umbral_semana, n_vol_sem, hold_barras, objetivo_atr, n_atr)

    cond_semana_debil = ind["weekly_ret_prev"] < ind["umbral_ret"]
    raw_entry = (ind["is_first_bar_of_week"] > 0.5) & cond_semana_debil
    raw_entry = raw_entry.fillna(False).values

    close = df["close"].values
    atr_vals = ind["atr"].values
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            price_gain = close[i] - entry_price
            hit_target = (not np.isnan(entry_atr)) and (
                price_gain >= objetivo_atr * entry_atr
            )
            hit_horizon = bars_in_pos >= hold_barras
            if hit_target or hit_horizon:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_pos = 0
            continue

        if raw_entry[i] and not np.isnan(atr_vals[i]):
            entries[i] = True
            in_position = True
            entry_price = close[i]
            entry_atr = atr_vals[i]
            bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits