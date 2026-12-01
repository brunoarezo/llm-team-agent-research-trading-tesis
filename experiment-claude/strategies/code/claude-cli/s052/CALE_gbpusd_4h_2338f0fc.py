import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 2, "int"),
    "dia_salida": (2, 4, "int"),
    "atr_n": (8, 40, "int"),
    "atr_max": (1.2, 3.0, "float"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, dia_entrada, dia_salida, atr_n, atr_max, stop_atr):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    week_id = pd.Series(idx.isocalendar().week.values, index=idx).astype(int) \
        + pd.Series(idx.isocalendar().year.values, index=idx).astype(int) * 100

    atr = _atr(df, atr_n)
    atr_median_long = atr.rolling(atr_n * 10, min_periods=atr_n * 5).median()

    # Apertura de la primera barra de cada semana calendario (no necesariamente dia_entrada exacto)
    is_new_week = week_id != week_id.shift(1)
    week_open = df["open"].where(is_new_week).ffill()

    # Cierre de la última barra observada de la semana ANTERIOR (viernes cierre, materializado antes
    # de la barra actual): tomamos el último close visto antes de que empiece la semana en curso.
    last_close_prev_week = df["close"].where(is_new_week.shift(-1).fillna(False).infer_objects(copy=False).astype(bool))
    # infer_objects para evitar warning de tipos; reconstruimos de forma causal:
    prev_week_close = df["close"].shift(1).where(is_new_week).ffill()
    prev_week_open = week_open.shift(1).where(is_new_week).ffill()
    # Retorno de la semana anterior completa (ya materializado al llegar la barra actual)
    ret_prev_week = (prev_week_close / prev_week_open) - 1.0
    ret_prev_week = ret_prev_week.ffill()

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["week_id"] = week_id
    out["atr"] = atr
    out["atr_median_long"] = atr_median_long
    out["ret_prev_week"] = ret_prev_week
    out["is_new_week"] = is_new_week
    return out


def generate_signals(df, dia_entrada, dia_salida, atr_n, atr_max, stop_atr):
    ind = indicators(df, dia_entrada, dia_salida, atr_n, atr_max, stop_atr)
    idx = df.index

    dow = ind["dow"]
    week_id = ind["week_id"]
    atr = ind["atr"]
    atr_median_long = ind["atr_median_long"]
    ret_prev_week = ind["ret_prev_week"]

    n = len(df)
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    valid_calendar = atr.notna() & atr_median_long.notna() & ret_prev_week.notna()

    entry_cond_base = (
        (dow == dia_entrada)
        & (ret_prev_week < 0)
        & (atr < atr_max * atr_median_long)
        & valid_calendar
    )

    # Solo la primera barra del día de entrada dentro de cada semana (por si el timeframe 4h
    # tiene varias barras en el mismo día de semana).
    is_first_bar_of_entry_day = (dow == dia_entrada) & (dow.shift(1) != dia_entrada)
    # Cubrir también el primer registro de la serie.
    is_first_bar_of_entry_day.iloc[0] = dow.iloc[0] == dia_entrada

    entry_signal = entry_cond_base & is_first_bar_of_entry_day

    entries_arr = entry_signal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    dow_arr = dow.to_numpy()
    week_arr = week_id.to_numpy()
    close_arr = df["close"].to_numpy(dtype=float)
    open_arr = df["open"].to_numpy(dtype=float)
    atr_arr = atr.to_numpy(dtype=float)

    in_position = False
    entry_price = np.nan
    entry_week = None
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            # condicion de stop por perdida acumulada
            if not np.isnan(entry_atr) and entry_atr > 0:
                loss = entry_price - close_arr[i]
                if loss > stop_atr * entry_atr:
                    exits_arr[i] = True
                    in_position = False
                    entry_price = np.nan
                    entry_week = None
                    entry_atr = np.nan
                    continue

            # condicion de cierre: ultima barra observada del dia_salida dentro de la misma semana
            same_week = week_arr[i] == entry_week
            is_exit_day = dow_arr[i] == dia_salida
            is_last_bar_of_exit_day = True
            if i + 1 < n:
                if week_arr[i + 1] == entry_week and dow_arr[i + 1] == dia_salida:
                    is_last_bar_of_exit_day = False

            if same_week and is_exit_day and is_last_bar_of_exit_day:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_week = None
                entry_atr = np.nan
                continue

            # cierre forzado si la semana cambio sin haber encontrado el dia de salida
            # (ej. festivo/gap de datos)
            if week_arr[i] != entry_week:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_week = None
                entry_atr = np.nan
                # no continue: esta misma barra podria re-evaluarse como entrada abajo

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = open_arr[i]
            entry_week = week_arr[i]
            entry_atr = atr_arr[i]

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits