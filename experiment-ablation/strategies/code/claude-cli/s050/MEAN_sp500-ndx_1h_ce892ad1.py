import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 60, "int"),
    "z_in": (0.5, 3.0, "float"),
    "pct_filter": (0.70, 0.98, "float"),
    "target_frac": (0.2, 0.9, "float"),
    "stop_mult": (1.2, 4.0, "float"),
}


def _common_index(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    return idx.sort_values()


def _build_core(df_a, df_b, ventana, pct_filter):
    idx = _common_index(df_a, df_b)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_a) - np.log(close_b)
    hour = idx.hour
    date = idx.normalize()
    day_key = pd.Series(date, index=idx)

    is_ref_hour = pd.Series(hour == 13, index=idx)
    is_open_hour = pd.Series(hour == 14, index=idx)

    # s_ref: valor de s en la barra de 13:00 UTC (pre-apertura), propagado
    # SOLO hacia adelante dentro del mismo dia; nunca hacia atras ni entre dias.
    s_ref_raw = s.where(is_ref_hour)
    s_ref = s_ref_raw.groupby(day_key).ffill()
    reached_ref = is_ref_hour.groupby(day_key).cumsum() > 0
    s_ref = s_ref.where(reached_ref)

    # salto respecto a la referencia; solo tiene sentido desde 13:00 en adelante
    d = s - s_ref

    # salto de apertura, definido EXCLUSIVAMENTE en la barra de 14:00 de cada dia
    d_open_daily = d.where(is_open_hour).dropna()
    d_open_daily.index = d_open_daily.index.normalize()
    d_open_daily = d_open_daily[~d_open_daily.index.duplicated(keep="first")]

    # s_ref fijado en la barra de 14:00 (nivel de referencia del dia), para
    # definir los niveles de objetivo/stop del trade
    sref_daily = s_ref.where(is_open_hour).dropna()
    sref_daily.index = sref_daily.index.normalize()
    sref_daily = sref_daily[~sref_daily.index.duplicated(keep="first")]

    # desviacion tipica de los saltos de apertura de los ultimos N dias (causal:
    # usa unicamente el dia actual y dias anteriores, todos ya conocidos al
    # cierre de la barra de 14:00 del dia actual)
    std_daily = d_open_daily.rolling(ventana, min_periods=ventana).std()

    # umbral de "decil superior": percentil calculado SOLO con dias ANTERIORES
    # (shift(1) positivo = usar el pasado, nunca el futuro)
    thresh_daily = (
        std_daily.expanding(min_periods=max(ventana, 10)).quantile(pct_filter).shift(1)
    )

    zd_daily = d_open_daily / std_daily.replace(0.0, np.nan)

    return {
        "idx": idx,
        "s": s,
        "s_ref": s_ref,
        "d": d,
        "hour": hour,
        "date": date,
        "is_open_hour": is_open_hour,
        "d_open_daily": d_open_daily,
        "sref_daily": sref_daily,
        "std_daily": std_daily,
        "thresh_daily": thresh_daily,
        "zd_daily": zd_daily,
    }


def indicators(df_a, df_b, ventana, z_in, pct_filter, target_frac, stop_mult):
    core = _build_core(df_a, df_b, ventana, pct_filter)
    idx = core["idx"]
    day_key = pd.Series(core["date"], index=idx)
    is_open_hour = core["is_open_hour"]

    def _map_only_open_bar(daily_series):
        mapped = day_key.map(daily_series)
        return mapped.where(is_open_hour)

    out = pd.DataFrame(index=idx)
    out["s"] = core["s"]
    out["s_ref"] = core["s_ref"]
    out["d"] = core["d"]
    out["d_open"] = _map_only_open_bar(core["d_open_daily"])
    out["std_d"] = _map_only_open_bar(core["std_daily"])
    out["thresh_std_d"] = _map_only_open_bar(core["thresh_daily"])
    out["zd"] = _map_only_open_bar(core["zd_daily"])
    return out


def generate_signals(df_a, df_b, ventana, z_in, pct_filter, target_frac, stop_mult):
    core = _build_core(df_a, df_b, ventana, pct_filter)
    idx = core["idx"]
    n = len(idx)

    s_vals = core["s"].values
    hours = core["hour"]
    dates = core["date"]

    d_map = core["d_open_daily"]
    sref_map = core["sref_daily"]
    std_map = core["std_daily"]
    thresh_map = core["thresh_daily"]
    zd_map = core["zd_daily"]

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    in_pos = 0  # 0 = flat, 1 = largo el spread, -1 = corto el spread
    entry_bar_date = None
    entry_idx_pos = None
    target_level = None
    stop_level = None

    for i in range(n):
        cur_date = dates[i]
        h = hours[i]
        price = s_vals[i]

        if in_pos != 0:
            if cur_date != entry_bar_date:
                # salvaguarda: nunca deberia mantenerse a otro dia
                if in_pos == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                in_pos = 0
                continue

            if i > entry_idx_pos:
                if in_pos == 1:
                    hit_target = price >= target_level
                    hit_stop = price <= stop_level
                else:
                    hit_target = price <= target_level
                    hit_stop = price >= stop_level
                is_time_exit = h >= 20

                if hit_target or hit_stop or is_time_exit:
                    if in_pos == 1:
                        exits_long[i] = True
                    else:
                        exits_short[i] = True
                    in_pos = 0
                continue

        if in_pos == 0 and h == 14:
            d0 = d_map.get(cur_date, np.nan)
            zd0 = zd_map.get(cur_date, np.nan)
            th0 = thresh_map.get(cur_date, np.nan)
            sref0 = sref_map.get(cur_date, np.nan)
            std0 = std_map.get(cur_date, np.nan)

            valid = not (
                np.isnan(d0) or np.isnan(zd0) or np.isnan(th0)
                or np.isnan(sref0) or np.isnan(std0)
            )
            if valid:
                std_ok = std0 > 0.0 and std0 <= th0
                if std_ok and zd0 < -z_in:
                    in_pos = 1
                    entry_bar_date = cur_date
                    entry_idx_pos = i
                    target_level = sref0 + (1.0 - target_frac) * d0
                    stop_level = sref0 + stop_mult * d0
                    entries_long[i] = True
                elif std_ok and zd0 > z_in:
                    in_pos = -1
                    entry_bar_date = cur_date
                    entry_idx_pos = i
                    target_level = sref0 + (1.0 - target_frac) * d0
                    stop_level = sref0 + stop_mult * d0
                    entries_short[i] = True

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short