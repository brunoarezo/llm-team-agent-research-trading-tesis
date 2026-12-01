import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mom_lookback_days": (5, 30, "int"),
    "vol_lookback_days": (10, 50, "int"),
    "exit_mom_days": (3, 8, "int"),
    "trail_atr_mult": (1.5, 4.0, "float"),
}


def _weekday_mask(df):
    # Lunes=0 ... Domingo=6. Día hábil = lunes a viernes.
    return df.index.dayofweek < 5


def _weekday_logret(df):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    mask = pd.Series(_weekday_mask(df), index=df.index)
    # Las barras de fin de semana no aportan retorno a la serie de día hábil:
    # se marcan como 0 para no romper el índice continuo del dataframe,
    # pero no participan en ninguna suma/std posterior salvo a través de
    # su propio valor (0), que es neutro.
    weekday_log_ret = log_ret.where(mask, 0.0)
    return weekday_log_ret, mask


def _bars_per_day(df):
    # Timeframe 4h => 6 barras por día. Se infiere de forma robusta
    # a partir de la frecuencia mediana del índice, sin usar información futura.
    if len(df.index) > 1:
        diffs = df.index.to_series().diff().dropna()
        median_hours = diffs.median().total_seconds() / 3600.0
        if median_hours <= 0:
            median_hours = 4.0
        bars = int(round(24.0 / median_hours))
        return max(bars, 1)
    return 6


def indicators(df, mom_lookback_days, vol_lookback_days, exit_mom_days, trail_atr_mult):
    bars_per_day = _bars_per_day(df)

    weekday_log_ret, weekday_mask = _weekday_logret(df)

    mom_window = max(int(mom_lookback_days * bars_per_day), 1)
    vol_window = max(int(vol_lookback_days * bars_per_day), 1)
    exit_window = max(int(exit_mom_days * bars_per_day), 1)

    # Suma de retornos de día hábil (fin de semana contribuye 0, no distorsiona).
    mom_sum = weekday_log_ret.rolling(window=mom_window, min_periods=mom_window).sum()

    # Desviación típica de los retornos de día hábil (fin de semana = 0 no debería
    # contaminar la dispersión real; para evitarlo, se calcula sobre la sub-serie
    # de solo días hábiles y luego se reindexa hacia adelante, sin mirar al futuro).
    weekday_only_ret = weekday_log_ret[weekday_mask]
    weekday_vol = weekday_only_ret.rolling(window=vol_window, min_periods=vol_window).std()
    # Reindexar a la grilla completa de 4h usando únicamente valores ya conocidos
    # hasta cada instante (ffill no mira al futuro: solo repite el último valor pasado).
    vol_weekday = weekday_vol.reindex(df.index).ffill()

    tsmom = mom_sum / vol_weekday.replace(0.0, np.nan)

    exit_mom_sum = weekday_log_ret.rolling(window=exit_window, min_periods=exit_window).sum()

    # ATR de 20 barras (en barras de 4h, sin filtrar por día hábil: es un stop
    # de riesgo de precio, debe reaccionar a toda la serie incluido el fin de semana).
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    out = pd.DataFrame({
        "tsmom": tsmom,
        "exit_mom_sum": exit_mom_sum,
        "atr20": atr20,
        "weekday_vol": vol_weekday,
    }, index=df.index)
    return out


def generate_signals(df, mom_lookback_days, vol_lookback_days, exit_mom_days, trail_atr_mult):
    ind = indicators(df, mom_lookback_days, vol_lookback_days, exit_mom_days, trail_atr_mult)

    tsmom = ind["tsmom"]
    exit_mom_sum = ind["exit_mom_sum"]
    atr20 = ind["atr20"]

    entries_raw = (tsmom > 0) & tsmom.notna()
    exit_mom_negative = (exit_mom_sum < 0) & exit_mom_sum.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max_close = -np.inf

    close = df["close"].values
    entries_raw_vals = entries_raw.values
    exit_mom_neg_vals = exit_mom_negative.values
    atr_vals = atr20.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                running_max_close = close[i]
        else:
            # Actualizar máximo de cierre alcanzado desde la entrada (hasta la barra actual).
            if close[i] > running_max_close:
                running_max_close = close[i]

            atr_val = atr_vals[i]
            trailing_stop_hit = False
            if not math.isnan(atr_val):
                trailing_stop_hit = close[i] < (running_max_close - trail_atr_mult * atr_val)

            momentum_exit = bool(exit_mom_neg_vals[i])

            if momentum_exit or trailing_stop_hit:
                exits.iloc[i] = True
                in_position = False
                running_max_close = -np.inf

    return entries, exits