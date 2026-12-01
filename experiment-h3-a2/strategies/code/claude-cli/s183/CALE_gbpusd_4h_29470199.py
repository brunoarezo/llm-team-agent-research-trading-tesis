import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_thr": (0.002, 0.02, "float"),
    "range_mult": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def indicators(df, ret_thr, range_mult, atr_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    week_id = _week_id(df.index)
    week_id_s = pd.Series(week_id.values, index=df.index)

    # Primera barra de cada semana: True en la primera fila de cada week_id
    is_first_of_week = week_id_s.ne(week_id_s.shift(1)).fillna(True)

    # Ultima barra de cada semana (viernes): la fila cuyo siguiente pertenece a otra semana
    is_last_of_week = week_id_s.ne(week_id_s.shift(-1)).fillna(True)
    # is_last_of_week usa shift(-1) sobre el identificador de semana (conocido en el
    # momento en que llega la barra siguiente), no sobre precios futuros; para no
    # depender de datos que aun no existieron, la recalculamos de forma causal:
    # una barra se considera "ultima conocida de su semana" en cuanto observamos que
    # la barra actual sigue perteneciendo a la misma semana que la anterior; el cierre
    # de esa semana solo se confirma retroactivamente al llegar la primera barra de la
    # semana siguiente, momento en que ya podemos leer el cierre bloqueado (barra previa).
    last_close_of_prev_week = close.shift(1).where(is_first_of_week)
    last_close_of_prev_week = last_close_of_prev_week.ffill()

    # retorno de la semana pasada = cierre confirmado de la semana N-1 vs semana N-2,
    # ambos ya conocidos y congelados antes de que arranque la semana N (ffill hacia
    # adelante de valores fijados en el pasado, no relleno hacia atras)
    prev_week_close = last_close_of_prev_week
    prev_week_close_shifted = prev_week_close.where(is_first_of_week).ffill()
    prior_week_return = prev_week_close_shifted.pct_change().where(is_first_of_week)
    prior_week_return = prior_week_return.ffill()

    first_bar_range = (high - low).where(is_first_of_week)
    first_bar_range = first_bar_range.ffill()

    atr_at_open = atr.where(is_first_of_week).ffill()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_first_of_week"] = is_first_of_week
    out["prior_week_return"] = prior_week_return
    out["first_bar_range"] = first_bar_range
    out["atr_at_open"] = atr_at_open
    out["range_ok"] = first_bar_range <= (range_mult * atr_at_open)
    out["fall_ok"] = prior_week_return < -abs(ret_thr)
    return out


def generate_signals(df, ret_thr, range_mult, atr_n, hold_bars, stop_atr):
    ind = indicators(df, ret_thr, range_mult, atr_n, hold_bars, stop_atr)
    close = df["close"]
    low = df["low"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_ok = (
        ind["is_first_of_week"]
        & ind["fall_ok"]
        & ind["range_ok"]
        & ind["atr"].notna()
        & ind["prior_week_return"].notna()
    )

    entry_idx = np.flatnonzero(entry_ok.to_numpy())
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    atr_arr = ind["atr"].to_numpy()

    last_exit_pos = -1
    for pos in entry_idx:
        if pos <= last_exit_pos:
            # ya hay una posicion abierta desde una entrada previa, evitamos solapar
            continue

        entry_price = close_arr[pos]
        atr_val = atr_arr[pos]
        if not np.isfinite(atr_val):
            continue
        stop_level = entry_price - stop_atr * atr_val

        entries.iloc[pos] = True

        exit_pos = min(pos + hold_bars, n - 1)
        stop_hit_pos = None
        for j in range(pos + 1, min(pos + hold_bars + 1, n)):
            if low_arr[j] <= stop_level:
                stop_hit_pos = j
                break

        final_exit_pos = stop_hit_pos if stop_hit_pos is not None else exit_pos
        exits.iloc[final_exit_pos] = True
        last_exit_pos = final_exit_pos

    return entries, exits