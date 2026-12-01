import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "close_hour": (18, 21, "int"),
    "k_entry": (0.5, 2.5, "float"),
    "vol_lookback": (5, 30, "int"),
    "m_bars": (1, 4, "int"),
    "k_exit": (0.5, 3.0, "float"),
}


def _prep(df, close_hour, vol_lookback):
    idx = df.index
    dow = idx.dayofweek  # 0=Mon ... 4=Fri, 5=Sat, 6=Sun
    hour = idx.hour

    is_friday = pd.Series(dow == 4, index=idx)
    is_monday = pd.Series(dow == 0, index=idx)

    # Barra de "cierre" del viernes: última barra de 2h del viernes con hora
    # >= close_hour (configurable). Se aproxima con una franja de 2h que
    # contiene close_hour.
    friday_close_bar = is_friday & (hour >= close_hour) & (hour < close_hour + 2)

    # Retorno acumulado del viernes desde la apertura del día hasta la barra
    # actual, usando solo barras ya cerradas (close de la barra actual vs
    # open de la primera barra del viernes).
    day_id = idx.normalize()
    friday_day_open = df["open"].where(is_friday).groupby(day_id.where(is_friday)).transform("first")
    friday_cum_ret = (df["close"] - friday_day_open) / friday_day_open

    # Retorno diario (close a close del último bar de cada día) para estimar
    # volatilidad de referencia, solo con datos pasados (shift(1)).
    daily_close = df["close"].groupby(day_id).transform("last")
    daily_close_series = df["close"].where(df.index == df.index)  # placeholder no-op
    # Construimos serie de un valor por día (retorno diario) reindexada a barras,
    # y usamos rolling sobre el histórico de días ya cerrados (shift 1 barra).
    daily_ret_per_bar = daily_close.pct_change()
    # volatilidad rolling de los retornos diarios (una vez por día, propagada),
    # calculada solo con información pasada: shift(1) antes del rolling.
    rolling_std = daily_ret_per_bar.shift(1).rolling(vol_lookback, min_periods=max(3, vol_lookback // 3)).std()

    return friday_close_bar, is_monday, friday_cum_ret, rolling_std, day_id


def indicators(df, close_hour, k_entry, vol_lookback, m_bars, k_exit):
    friday_close_bar, is_monday, friday_cum_ret, rolling_std, day_id = _prep(
        df, close_hour, vol_lookback
    )

    threshold = -k_entry * rolling_std

    out = pd.DataFrame(index=df.index)
    out["friday_close_bar"] = friday_close_bar.astype(float)
    out["is_monday"] = is_monday.astype(float)
    out["friday_cum_ret"] = friday_cum_ret
    out["rolling_daily_std"] = rolling_std
    out["entry_threshold"] = threshold
    out["dislocation_score"] = friday_cum_ret - threshold  # <0 implica señal potencial
    return out


def generate_signals(df, close_hour, k_entry, vol_lookback, m_bars, k_exit):
    friday_close_bar, is_monday, friday_cum_ret, rolling_std, day_id = _prep(
        df, close_hour, vol_lookback
    )

    threshold = -k_entry * rolling_std

    entries_raw = (
        friday_close_bar
        & (friday_cum_ret < threshold)
        & rolling_std.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    in_position = False
    bars_since_monday_open = 0
    monday_open_seen = False

    entries_pos = entries_raw.values
    is_monday_vals = is_monday.values
    close_vals = df["close"].values
    day_id_vals = day_id.values

    i_entry_idx = None

    for i in range(n):
        if entries_pos[i] and not in_position:
            entries.iloc[i] = True
            in_position = True
            entry_price = close_vals[i]
            monday_open_seen = False
            bars_since_monday_open = 0
            continue

        if in_position:
            if is_monday_vals[i]:
                if not monday_open_seen:
                    monday_open_seen = True
                    bars_since_monday_open = 0
                else:
                    bars_since_monday_open += 1

                cum_ret_since_entry = (close_vals[i] - entry_price) / entry_price

                exit_by_time = monday_open_seen and bars_since_monday_open >= (m_bars - 1)
                exit_by_target = cum_ret_since_entry > (k_exit * rolling_std.iloc[i]) if not math.isnan(rolling_std.iloc[i]) else False

                if exit_by_time or exit_by_target:
                    exits.iloc[i] = True
                    in_position = False
                    entry_price = np.nan

    return entries, exits