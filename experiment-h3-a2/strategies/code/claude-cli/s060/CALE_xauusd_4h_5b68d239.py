import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 20, "int"),   # hora (servidor) a partir de la cual se busca la barra de apertura del lunes
    "hora_salida": (0, 20, "int"),    # hora (servidor) a partir de la cual se busca la barra de cierre del martes
    "lookback_sem": (3, 26, "int"),   # nº de cierres semanales previos usados para el filtro de "extremo alcista"
    "stop_atr": (0.5, 5.0, "float"),  # múltiplo de ATR(14) para el stop de salida anticipada
}


def _weekly_causal_series(df):
    """
    Construye, sin usar información futura, tres series diarias (una por
    fecha calendario) que solo quedan visibles a partir del día SIGUIENTE
    al viernes al que corresponden:
      - weekly_close_lag   : último close conocido del viernes anterior
      - weekly_rollmax_lag : máximo de los `lookback_sem` cierres semanales
                              (viernes) previos a ese viernes
      - weekly_filter_lag  : 1.0 si close_viernes < weekly_rollmax de ese
                              viernes, 0.0 en caso contrario, NaN si no hay
                              historial suficiente
    Se calculan por separado del parámetro lookback_sem y se devuelven
    junto con day_id para poder mapearlas de vuelta a las barras intradía.
    """
    idx = df.index
    day_id = idx.normalize()

    daily_close = df["close"].groupby(day_id).last().sort_index()
    all_days = pd.date_range(daily_close.index.min(), daily_close.index.max(), freq="D")
    daily_close_full = daily_close.reindex(all_days)

    fri_mask = all_days.dayofweek == 4
    friday_only = daily_close_full[fri_mask].dropna()

    return daily_close_full, all_days, fri_mask, friday_only, day_id


def _weekly_filter_for_bars(df, lookback_sem):
    daily_close_full, all_days, fri_mask, friday_only, day_id = _weekly_causal_series(df)

    friday_rollmax_prev = friday_only.rolling(
        window=int(lookback_sem), min_periods=int(lookback_sem)
    ).max().shift(1)

    friday_filter = (friday_only < friday_rollmax_prev).astype(float)
    friday_filter[friday_rollmax_prev.isna()] = np.nan

    # Series diarias completas (NaN fuera de los viernes), luego ffill y
    # lag de 1 día calendario para garantizar causalidad estricta.
    close_series = pd.Series(np.nan, index=all_days)
    close_series.loc[friday_only.index] = friday_only.values
    weekly_close_lag = close_series.ffill().shift(1)

    rollmax_series = pd.Series(np.nan, index=all_days)
    rollmax_series.loc[friday_rollmax_prev.index] = friday_rollmax_prev.values
    weekly_rollmax_lag = rollmax_series.ffill().shift(1)

    filter_series = pd.Series(np.nan, index=all_days)
    filter_series.loc[friday_filter.index] = friday_filter.values
    weekly_filter_lag = filter_series.ffill().shift(1)

    weekly_close_for_bar = weekly_close_lag.reindex(day_id.values).values
    weekly_rollmax_for_bar = weekly_rollmax_lag.reindex(day_id.values).values
    weekly_filter_for_bar = weekly_filter_lag.reindex(day_id.values).values

    return weekly_close_for_bar, weekly_rollmax_for_bar, weekly_filter_for_bar


def _atr14(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=14, min_periods=14).mean()


def indicators(df, hora_entrada, hora_salida, lookback_sem, stop_atr):
    atr14 = _atr14(df)
    weekly_close_for_bar, weekly_rollmax_for_bar, weekly_filter_for_bar = _weekly_filter_for_bars(
        df, lookback_sem
    )

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["weekly_close_lag"] = weekly_close_for_bar
    out["weekly_rollmax_lag"] = weekly_rollmax_for_bar
    out["weekly_filter"] = weekly_filter_for_bar
    out["hour"] = df.index.hour
    out["dow"] = df.index.dayofweek
    return out


def generate_signals(df, hora_entrada, hora_salida, lookback_sem, stop_atr):
    idx = df.index
    n = len(df)

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    day_id = pd.Series(idx.normalize(), index=idx)

    is_monday = dow == 0
    is_tuesday = dow == 1

    cand_entry_hour = is_monday & (hour >= int(hora_entrada))
    prev_same_day_entry = cand_entry_hour.shift(1, fill_value=False) & (day_id == day_id.shift(1))
    first_entry_hour = cand_entry_hour & ~prev_same_day_entry

    cand_exit_hour = is_tuesday & (hour >= int(hora_salida))
    prev_same_day_exit = cand_exit_hour.shift(1, fill_value=False) & (day_id == day_id.shift(1))
    first_exit_hour = cand_exit_hour & ~prev_same_day_exit

    atr14 = _atr14(df)
    _, _, weekly_filter_for_bar = _weekly_filter_for_bars(df, lookback_sem)
    filter_ok = pd.Series(weekly_filter_for_bar == 1.0, index=idx)

    entry_candidate = (first_entry_hour & filter_ok & atr14.notna()).to_numpy()
    exit_scheduled = first_exit_hour.to_numpy()
    close_arr = df["close"].to_numpy()
    atr_arr = atr14.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if entry_candidate[i]:
                entries[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
        else:
            stop_hit = False
            if not np.isnan(entry_atr) and entry_atr > 0:
                loss = entry_price - close_arr[i]
                if loss > stop_atr * entry_atr:
                    stop_hit = True
            if stop_hit or exit_scheduled[i]:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s