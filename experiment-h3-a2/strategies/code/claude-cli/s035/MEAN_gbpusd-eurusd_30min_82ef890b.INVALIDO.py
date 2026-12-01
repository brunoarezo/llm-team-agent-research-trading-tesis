import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),        # sesiones (días) usadas para normalizar el desplazamiento y el rango
    "umbral_z": (0.5, 3.0, "float"),    # múltiplo de sd para considerar el spread barato/caro
    "filtro_rango": (1.5, 4.0, "float"),# múltiplo de la mediana de rango que invalida el día (noticia)
    "stop_mult": (1.2, 3.5, "float"),   # múltiplo del desplazamiento inicial que dispara el stop
    "max_hold_barras": (6, 20, "int"),  # nº máximo de barras de 30min en posición
}


def _daily_series(df, mask, value_col):
    """Toma el primer valor de value_col en cada día para las barras donde mask es True."""
    sub = df.loc[mask, ["date", value_col]]
    return sub.groupby("date")[value_col].first()


def indicators(df_a, df_b, ventana, umbral_z, filtro_rango, stop_mult, max_hold_barras):
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    s = np.log(a["close"]) - np.log(b["close"])

    df = pd.DataFrame(index=idx)
    df["s"] = s
    df["date"] = idx.date
    df["hour"] = idx.hour
    df["minute"] = idx.minute
    df["high_a"] = a["high"]
    df["low_a"] = a["low"]

    is_prefix = (df["hour"] == 15) & (df["minute"] == 0)   # 15:00 Londres, previo al fixing
    is_fix = (df["hour"] == 16) & (df["minute"] == 30)      # 16:30 Londres, cierre de la ventana del fixing
    is_session = (df["hour"] >= 8) & (df["hour"] < 17)      # sesión europea de gbpusd hasta el fixing

    s_prefix_by_day = _daily_series(df, is_prefix, "s")
    s_fix_by_day = _daily_series(df, is_fix, "s")
    d_by_day = (s_fix_by_day - s_prefix_by_day).dropna().sort_index()

    min_p = max(10, ventana // 2)
    sd_by_day = d_by_day.shift(1).rolling(ventana, min_periods=min_p).std()
    zscore_by_day = d_by_day / sd_by_day.replace(0, np.nan)

    sess = df.loc[is_session, ["date", "high_a", "low_a"]]
    agg = sess.groupby("date").agg(hi=("high_a", "max"), lo=("low_a", "min"))
    range_by_day = (agg["hi"] - agg["lo"]).sort_index()
    median_range_by_day = range_by_day.shift(1).rolling(ventana, min_periods=min_p).median()
    range_ratio_by_day = range_by_day / median_range_by_day.replace(0, np.nan)

    # Localiza la barra siguiente al cierre de la ventana del fixing (donde se decide y ejecuta la entrada)
    fix_positions = np.flatnonzero(is_fix.values)
    entry_positions = fix_positions + 1
    valid = entry_positions < len(idx)
    fix_positions = fix_positions[valid]
    entry_positions = entry_positions[valid]

    n = len(idx)
    d_col = np.full(n, np.nan)
    sd_col = np.full(n, np.nan)
    z_col = np.full(n, np.nan)
    rr_col = np.full(n, np.nan)
    s_prefix_col = np.full(n, np.nan)
    s_fix_col = np.full(n, np.nan)
    is_entry_bar = np.zeros(n, dtype=bool)

    dates_arr = df["date"].values
    for fp, ep in zip(fix_positions, entry_positions):
        day = dates_arr[fp]
        if day in d_by_day.index and day in zscore_by_day.index and day in range_ratio_by_day.index:
            d_val = d_by_day.get(day, np.nan)
            sd_val = sd_by_day.get(day, np.nan)
            z_val = zscore_by_day.get(day, np.nan)
            rr_val = range_ratio_by_day.get(day, np.nan)
            sp_val = s_prefix_by_day.get(day, np.nan)
            sf_val = s_fix_by_day.get(day, np.nan)
            if not (np.isnan(d_val) or np.isnan(sd_val) or np.isnan(z_val) or np.isnan(rr_val)):
                d_col[ep] = d_val
                sd_col[ep] = sd_val
                z_col[ep] = z_val
                rr_col[ep] = rr_val
                s_prefix_col[ep] = sp_val
                s_fix_col[ep] = sf_val
                is_entry_bar[ep] = True

    df["d"] = d_col
    df["sd"] = sd_col
    df["zscore"] = z_col
    df["range_ratio"] = rr_col
    df["s_prefix"] = s_prefix_col
    df["s_fix"] = s_fix_col
    df["is_entry_bar"] = is_entry_bar

    return df[["s", "d", "sd", "zscore", "range_ratio", "s_prefix", "s_fix", "is_entry_bar"]]


def generate_signals(df_a, df_b, ventana, umbral_z, filtro_rango, stop_mult, max_hold_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, filtro_rango, stop_mult, max_hold_barras)
    idx = ind.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    s = ind["s"].to_numpy()
    zscore = ind["zscore"].to_numpy()
    range_ratio = ind["range_ratio"].to_numpy()
    s_prefix = ind["s_prefix"].to_numpy()
    s_fix = ind["s_fix"].to_numpy()
    d = ind["d"].to_numpy()
    is_entry_bar = ind["is_entry_bar"].to_numpy()

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    entry_bar_idx = -1
    entry_s_fix = np.nan
    entry_s_prefix = np.nan
    entry_d = np.nan

    for i in range(n):
        if position == 0:
            if is_entry_bar[i] and range_ratio[i] <= filtro_rango:
                if zscore[i] < -umbral_z:
                    entries_long.iloc[i] = True
                    position = 1
                    entry_bar_idx = i
                    entry_s_fix = s_fix[i]
                    entry_s_prefix = s_prefix[i]
                    entry_d = d[i]
                elif zscore[i] > umbral_z:
                    entries_short.iloc[i] = True
                    position = -1
                    entry_bar_idx = i
                    entry_s_fix = s_fix[i]
                    entry_s_prefix = s_prefix[i]
                    entry_d = d[i]
        else:
            bars_held = i - entry_bar_idx
            exit_now = bars_held >= max_hold_barras

            if position == 1:
                if s[i] >= entry_s_prefix:
                    exit_now = True
                elif (entry_s_fix - s[i]) >= stop_mult * abs(entry_d):
                    exit_now = True
            else:
                if s[i] <= entry_s_prefix:
                    exit_now = True
                elif (s[i] - entry_s_fix) >= stop_mult * abs(entry_d):
                    exit_now = True

            if exit_now:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                entry_bar_idx = -1
                entry_s_fix = np.nan
                entry_s_prefix = np.nan
                entry_d = np.nan

    return entries_long, exits_long, entries_short, exits_short