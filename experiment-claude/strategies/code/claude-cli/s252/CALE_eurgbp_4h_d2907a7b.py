import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_sem": (0.1, 2.0, "float"),
    "n_atr": (4, 20, "int"),
    "hold_bars": (1, 10, "int"),
    "lower_third": (0.15, 0.5, "float"),
    "tp_frac": (0.3, 0.7, "float"),
}


def _weekly_features(df, n_atr, umbral_sem, tp_frac):
    """Construye, por semana (Lun-Dom, calendario ISO), estadisticos de esa
    semana y los desplaza una posicion para que representen SIEMPRE la
    ultima semana ya cerrada. Luego los mapea de vuelta a cada barra de 4h
    de la semana siguiente (barras aun no operadas)."""
    idx = df.index
    iso = idx.isocalendar()
    week_id = pd.Series(
        iso["year"].astype(int).values * 100 + iso["week"].astype(int).values,
        index=idx,
    )

    grp = df.groupby(week_id, sort=True)
    weekly = pd.DataFrame({
        "open": grp["open"].first(),
        "high": grp["high"].max(),
        "low": grp["low"].min(),
        "close": grp["close"].last(),
    })

    prev_close = weekly["close"].shift(1)
    rng = weekly["high"] - weekly["low"]
    tr = pd.concat(
        [
            rng,
            (weekly["high"] - prev_close).abs(),
            (weekly["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    weekly_atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    weekly_ret = weekly["close"] - weekly["open"]
    weekly_pos = (weekly["close"] - weekly["low"]) / rng.replace(0.0, np.nan)
    weekly_target = weekly["low"] + tp_frac * rng

    feat = pd.DataFrame({
        "pos_prev_week": weekly_pos,
        "ret_prev_week": weekly_ret,
        "atr_prev_week": weekly_atr,
        "target_level_prev_week": weekly_target,
    })
    # Todo lo anterior describe la semana "actual" del bloque semanal. Para
    # usarlo al operar la semana SIGUIENTE (unica info disponible, ya
    # cerrada) se desplaza una fila hacia adelante en el eje semanal.
    feat = feat.shift(1)
    feat["ret_threshold_prev_week"] = -umbral_sem * feat["atr_prev_week"]

    mapped = pd.DataFrame(index=idx)
    for col in feat.columns:
        mapped[col] = week_id.map(feat[col])

    return mapped


def indicators(df, umbral_sem, n_atr, hold_bars, lower_third, tp_frac):
    idx = df.index
    feat = _weekly_features(df, n_atr, umbral_sem, tp_frac)

    dates = idx.normalize()
    prev_dates = pd.Series(dates, index=idx).shift(1)
    first_bar_of_day = (dates != prev_dates.values).astype(int)
    monday_first_bar = ((idx.dayofweek == 0).astype(int) * first_bar_of_day)

    out = pd.DataFrame(index=idx)
    out["pos_prev_week"] = feat["pos_prev_week"]
    out["ret_prev_week"] = feat["ret_prev_week"]
    out["atr_prev_week"] = feat["atr_prev_week"]
    out["ret_threshold_prev_week"] = feat["ret_threshold_prev_week"]
    out["target_level_prev_week"] = feat["target_level_prev_week"]
    out["lower_third_level"] = lower_third
    out["monday_first_bar"] = monday_first_bar.astype(float)
    return out


def generate_signals(df, umbral_sem, n_atr, hold_bars, lower_third, tp_frac):
    ind = indicators(df, umbral_sem, n_atr, hold_bars, lower_third, tp_frac)

    entry_candidate = ind["monday_first_bar"] == 1.0
    cond_lower_third = ind["pos_prev_week"] <= lower_third
    cond_weak_week = ind["ret_prev_week"] < ind["ret_threshold_prev_week"]

    entries = (entry_candidate & cond_lower_third & cond_weak_week).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    high_arr = df["high"].to_numpy()
    target_arr = ind["target_level_prev_week"].to_numpy()

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        window_end = min(pos + hold_bars, n - 1)
        target = target_arr[pos]
        exit_pos = window_end
        if not np.isnan(target):
            for j in range(pos + 1, window_end + 1):
                if high_arr[j] >= target:
                    exit_pos = j
                    break
        exits.iloc[exit_pos] = True

    return entries, exits