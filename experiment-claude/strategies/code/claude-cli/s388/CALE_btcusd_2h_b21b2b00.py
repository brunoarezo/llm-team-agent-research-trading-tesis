import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "wk_drop": (0.3, 5.0, "float"),
    "vol_ratio": (0.3, 1.2, "float"),
    "hold_bars": (3, 30, "int"),
    "lookback_days": (5, 10, "int"),
}


def _weekend_stats(df, lookback_days):
    """Calcula, para cada barra, retorno acumulado del fin de semana previo
    (sabado+domingo) y ratio de volumen medio fin de semana vs semana habil
    previa. Todo usando solo datos ya cerrados (shift hacia atras)."""
    idx = df.index
    dow = idx.dayofweek  # lunes=0 ... domingo=6
    is_weekend = (dow == 5) | (dow == 6)
    is_weekday = ~is_weekend

    # fecha (solo dia) para agrupar por dia calendario
    day = pd.Series(idx.date, index=idx)

    close = df["close"]
    volume = df["volume"]

    # retorno log-return por barra, solo con datos pasados
    bar_ret = np.log(close / close.shift(1))

    weekend_ret = bar_ret.where(is_weekend, 0.0)
    weekend_vol = volume.where(is_weekend, np.nan)
    weekday_vol = volume.where(is_weekday, np.nan)

    # ventana en barras aproximada a partir de dias calendario
    bars_per_day = max(1, int(round(24 / 2)))  # timeframe 2h -> 12 barras/dia
    window_bars = lookback_days * bars_per_day

    # suma de retornos de fin de semana en la ventana reciente (pasada)
    weekend_cum_ret = weekend_ret.rolling(window=window_bars, min_periods=1).sum()

    # volumen medio de barras de fin de semana en la ventana
    weekend_avg_vol = weekend_vol.rolling(window=window_bars, min_periods=1).mean()

    # volumen medio de barras habiles en la ventana (semana previa aprox.)
    weekday_avg_vol = weekday_vol.rolling(window=window_bars, min_periods=1).mean()

    # todo esto solo usa informacion hasta la barra actual (incluida), que ya
    # esta cerrada en el momento de evaluar la señal de la barra de entrada
    return weekend_cum_ret, weekend_avg_vol, weekday_avg_vol


def indicators(df, wk_drop, vol_ratio, hold_bars, lookback_days):
    idx = df.index
    dow = idx.dayofweek

    weekend_cum_ret, weekend_avg_vol, weekday_avg_vol = _weekend_stats(df, lookback_days)

    vol_ratio_calc = weekend_avg_vol / weekday_avg_vol.replace(0, np.nan)

    # cierre del viernes previo (ultimo cierre antes de que empiece el fin
    # de semana), propagado hacia adelante sin usar datos futuros
    is_friday = dow == 4
    friday_close = df["close"].where(is_friday).ffill()

    is_monday = dow == 0

    out = pd.DataFrame(index=idx)
    out["weekend_cum_ret_pct"] = weekend_cum_ret * 100.0
    out["vol_ratio_calc"] = vol_ratio_calc
    out["friday_close"] = friday_close
    out["is_monday"] = is_monday.astype(float)
    out["wk_drop_param"] = wk_drop
    out["vol_ratio_param"] = vol_ratio
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, wk_drop, vol_ratio, hold_bars, lookback_days):
    idx = df.index
    dow = idx.dayofweek
    is_monday = dow == 0

    weekend_cum_ret, weekend_avg_vol, weekday_avg_vol = _weekend_stats(df, lookback_days)
    vol_ratio_calc = weekend_avg_vol / weekday_avg_vol.replace(0, np.nan)

    is_friday = dow == 4
    friday_close = df["close"].where(is_friday).ffill()

    cond_drop = (weekend_cum_ret * 100.0) < -wk_drop
    cond_vol = vol_ratio_calc < vol_ratio

    # primera barra del lunes (la primera barra cuyo dia es lunes, usando
    # cambio respecto a la barra previa para marcar solo la apertura)
    prev_dow = pd.Series(dow, index=idx).shift(1)
    first_monday_bar = is_monday & (prev_dow != 0)

    raw_entry = first_monday_bar & cond_drop & cond_vol & friday_close.notna()

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(raw_entry.to_numpy())
    n = len(idx)
    close_vals = df["close"].to_numpy()
    friday_close_vals = friday_close.to_numpy()

    last_exit_pos = -1
    for pos in entry_positions:
        if pos <= last_exit_pos:
            continue
        entries.iloc[pos] = True
        fc = friday_close_vals[pos]
        exit_pos = None
        max_pos = min(pos + hold_bars, n - 1)
        for j in range(pos + 1, max_pos + 1):
            if not math.isnan(fc) and close_vals[j] >= fc:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = max_pos
        if exit_pos > pos:
            exits.iloc[exit_pos] = True
            last_exit_pos = exit_pos
        else:
            last_exit_pos = pos

    return entries, exits