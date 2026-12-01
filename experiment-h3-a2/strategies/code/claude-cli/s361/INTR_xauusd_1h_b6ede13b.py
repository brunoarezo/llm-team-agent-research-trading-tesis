import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (11, 15, "int"),
    "n_prev": (2, 8, "int"),
    "f_max": (1.0, 4.0, "float"),
    "hold_bars": (2, 6, "int"),
}


def _returns(df):
    return df["close"].pct_change()


def indicators(df, hora_entrada, n_prev, f_max, hold_bars):
    ret = _returns(df)

    cum_ret_prev = ret.rolling(window=n_prev, min_periods=n_prev).sum()
    vol_100 = ret.rolling(window=100, min_periods=100).std()

    hour_of_bar = df.index.hour
    is_entry_hour = pd.Series(hour_of_bar == hora_entrada, index=df.index)

    ratio = cum_ret_prev.abs() / (vol_100 * np.sqrt(n_prev))

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["cum_ret_prev"] = cum_ret_prev
    out["vol_100"] = vol_100
    out["ratio_impulso"] = ratio
    out["is_entry_hour"] = is_entry_hour.astype(float)
    return out


def generate_signals(df, hora_entrada, n_prev, f_max, hold_bars):
    ind = indicators(df, hora_entrada, n_prev, f_max, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ratio = ind["ratio_impulso"].values
    is_entry_hour = ind["is_entry_hour"].values.astype(bool)
    valid = ind["vol_100"].notna().values & ind["cum_ret_prev"].notna().values

    dates = df.index.normalize()

    in_position = False
    last_entry_date = None
    exit_idx_pending = -1

    for i in range(n):
        if in_position:
            if i == exit_idx_pending:
                exits.iloc[i] = True
                in_position = False
            continue

        if not is_entry_hour[i] or not valid[i]:
            continue

        current_date = dates[i]
        if last_entry_date is not None and current_date == last_entry_date:
            continue

        if ratio[i] <= f_max:
            entries.iloc[i] = True
            in_position = True
            last_entry_date = current_date
            exit_idx_pending = i + hold_bars
            if exit_idx_pending >= n:
                # No hay suficientes barras para cerrar dentro de los datos;
                # se cierra en la última barra disponible.
                exit_idx_pending = n - 1
                if exit_idx_pending == i:
                    in_position = False
                    entries.iloc[i] = False

    return entries, exits