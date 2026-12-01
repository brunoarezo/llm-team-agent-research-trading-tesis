import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barra_entrada": (2, 8, "int"),
    "umbral_prev": (0.002, 0.02, "float"),
    "hold_bars": (1, 4, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _session_stats(df):
    """Construye, sin usar .shift(freq=...) ni look-ahead, todas las
    cantidades estructurales necesarias: clave de día, posición dentro del
    día, apertura del día, retorno de la sesión previa YA CERRADA, retorno
    intradía acumulado hasta la barra anterior, día de la semana, ATR(14) y
    posición absoluta de la última barra de cada día."""

    idx = df.index
    day_key = pd.Series(idx.normalize(), index=idx)

    row_pos = pd.Series(np.arange(len(df)), index=idx)
    pos_in_day = row_pos.groupby(day_key).cumcount()
    last_pos_of_day = row_pos.groupby(day_key).transform("max")

    day_open = df["open"].groupby(day_key).transform("first")

    # retorno intradía acumulado desde la apertura del día hasta la barra
    # anterior YA CERRADA (shift posicional de 1, sin especificar freq).
    prev_close = df["close"].shift(1)
    intraday_return_so_far = prev_close / day_open - 1.0
    intraday_return_so_far = intraday_return_so_far.where(pos_in_day > 0, np.nan)

    # agregados por día (open y close del día), indexados por día único,
    # y luego shift posicional (sin freq) para obtener los del día previo.
    day_open_agg = df["open"].groupby(day_key).first()
    day_close_agg = df["close"].groupby(day_key).last()
    day_open_agg = day_open_agg.sort_index()
    day_close_agg = day_close_agg.sort_index()

    prev_day_open = day_open_agg.shift(1)
    prev_day_close = day_close_agg.shift(1)
    r_prev_by_day = prev_day_close / prev_day_open - 1.0

    r_prev = day_key.map(r_prev_by_day)

    dow = pd.Series(idx.dayofweek, index=idx)

    prev_close_atr = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close_atr).abs(),
            (df["low"] - prev_close_atr).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(
        {
            "day_key": day_key,
            "pos_in_day": pos_in_day,
            "last_pos_of_day": last_pos_of_day,
            "day_open": day_open,
            "intraday_return_so_far": intraday_return_so_far,
            "r_prev": r_prev,
            "dow": dow,
            "atr14": atr14,
        },
        index=idx,
    )
    return out


def indicators(df, barra_entrada, umbral_prev, hold_bars, stop_atr):
    stats = _session_stats(df)

    out = pd.DataFrame(index=df.index)
    out["r_prev"] = stats["r_prev"]
    out["intraday_return_so_far"] = stats["intraday_return_so_far"]
    out["pos_in_day"] = stats["pos_in_day"]
    out["atr14"] = stats["atr14"]
    out["dow"] = stats["dow"]
    out["bar_entrada_objetivo"] = barra_entrada
    out["umbral_prev"] = umbral_prev
    out["hold_bars"] = hold_bars
    out["stop_atr"] = stop_atr
    return out


def generate_signals(df, barra_entrada, umbral_prev, hold_bars, stop_atr):
    stats = _session_stats(df)
    n = len(df)

    pos_in_day = stats["pos_in_day"].to_numpy()
    last_pos_of_day = stats["last_pos_of_day"].to_numpy()
    r_prev = stats["r_prev"].to_numpy()
    intraday_ret = stats["intraday_return_so_far"].to_numpy()
    dow = stats["dow"].to_numpy()
    atr14 = stats["atr14"].to_numpy()

    open_arr = df["open"].to_numpy()
    low_arr = df["low"].to_numpy()

    cond = (
        (pos_in_day == barra_entrada)
        & (r_prev < -umbral_prev)
        & (intraday_ret < 0)
        & (dow != 4)
        & ~np.isnan(r_prev)
        & ~np.isnan(intraday_ret)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_positions = np.where(cond)[0]

    for i in entry_positions:
        if i == 0:
            continue
        atr_i = atr14[i - 1]
        if np.isnan(atr_i):
            continue

        entries[i] = True

        day_end = int(last_pos_of_day[i])
        target_exit = min(i + hold_bars, day_end)

        entry_price = open_arr[i]
        stop_level = entry_price - stop_atr * atr_i

        exit_pos = target_exit
        for j in range(i + 1, target_exit + 1):
            if low_arr[j] <= stop_level:
                exit_pos = j
                break

        exits[exit_pos] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits