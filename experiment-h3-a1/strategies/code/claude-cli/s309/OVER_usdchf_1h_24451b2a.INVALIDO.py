import pandas as pd
import numpy as np

PARAM_SPACE = {
    "horas_previas": (1, 5, "int"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (1.2, 3.0, "float"),
    "hold_bars": (4, 30, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, horas_previas, atr_n, atr_mult, hold_bars):
    idx = df.index
    dow = idx.dayofweek  # viernes = 4
    is_friday = pd.Series(dow == 4, index=idx)

    # posición de la barra dentro del día (conteo de barras del día, 1-based)
    day_key = idx.normalize()
    bar_pos_in_day = pd.Series(np.arange(len(df)), index=idx).groupby(day_key).cumcount() + 1
    bars_in_day = bar_pos_in_day.groupby(day_key).transform("max")
    is_last_n_hours = (bars_in_day - bar_pos_in_day) < horas_previas

    # retorno acumulado del viernes hasta la barra actual
    friday_open = df["open"].where(is_friday).groupby(day_key).transform("first")
    friday_cum_ret = (df["close"] - friday_open) / friday_open

    atr = _atr(df, atr_n)
    atr_median = atr.rolling(200, min_periods=atr_n).median()
    atr_ratio = atr / atr_median

    friday_high_so_far = df["high"].where(is_friday).groupby(day_key).transform(
        lambda s: s.cummax()
    )

    out = pd.DataFrame(index=idx)
    out["is_friday_late"] = (is_friday & is_last_n_hours).astype(float)
    out["friday_cum_ret"] = friday_cum_ret
    out["atr"] = atr
    out["atr_ratio"] = atr_ratio
    out["friday_high_so_far"] = friday_high_so_far
    out["dow"] = dow.astype(float)
    return out


def generate_signals(df, horas_previas, atr_n, atr_mult, hold_bars):
    ind = indicators(df, horas_previas, atr_n, atr_mult, hold_bars)
    idx = df.index
    n = len(df)

    entry_cond = (
        (ind["is_friday_late"] == 1.0)
        & (ind["friday_cum_ret"] < 0)
        & (ind["atr_ratio"] <= atr_mult)
        & ind["friday_cum_ret"].notna()
        & ind["atr_ratio"].notna()
    )

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    dow = ind["dow"]
    day_key = idx.normalize()
    # último índice de barra de cada día
    day_last_pos = pd.Series(np.arange(n), index=idx).groupby(day_key).transform("max")
    positions_arr = np.arange(n)
    is_last_bar_of_day = positions_arr == day_last_pos.values

    entry_positions = np.where(entry_cond.values)[0]
    # solo la última barra elegible del viernes tardío por día (evita múltiples entradas el mismo día)
    used_days = set()
    final_entry_positions = []
    for pos in entry_positions[::-1]:
        d = day_key[pos]
        if d in used_days:
            continue
        if not is_last_bar_of_day[pos]:
            continue
        used_days.add(d)
        final_entry_positions.append(pos)
    final_entry_positions.sort()

    friday_high_vals = ind["friday_high_so_far"].values
    close_vals = df["close"].values
    dow_vals = dow.values

    for entry_pos in final_entry_positions:
        entries.iloc[entry_pos] = True
        friday_high = friday_high_vals[entry_pos]

        # buscar salida: barra hold_bars después del inicio de la próxima sesión (lunes),
        # o si el precio supera el máximo del viernes, o forzado al cierre del lunes.
        # localizar inicio del lunes siguiente
        monday_start_pos = None
        for p in range(entry_pos + 1, n):
            if dow_vals[p] == 0:  # lunes
                monday_start_pos = p
                break
        if monday_start_pos is None:
            # no hay lunes posterior en los datos: forzar salida en la última barra disponible
            exits.iloc[n - 1] = True
            continue

        # localizar última barra del lunes (para salida forzada)
        monday_last_pos = None
        for p in range(monday_start_pos, n):
            if dow_vals[p] == 0:
                monday_last_pos = p
            else:
                break

        target_hold_pos = min(monday_start_pos + hold_bars - 1, monday_last_pos)

        exit_pos = None
        for p in range(entry_pos + 1, target_hold_pos + 1):
            if close_vals[p] > friday_high:
                exit_pos = p
                break
        if exit_pos is None:
            exit_pos = target_hold_pos

        exits.iloc[exit_pos] = True

    return entries, exits