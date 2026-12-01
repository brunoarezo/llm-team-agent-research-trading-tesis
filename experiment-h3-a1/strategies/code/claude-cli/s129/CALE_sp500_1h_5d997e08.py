import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (12, 22, "int"),
    "hora_apertura": (6, 16, "int"),
    "dir_k": (0.2, 3.0, "float"),
    "norm_n": (10, 60, "int"),
    "hold_bars": (1, 5, "int"),
}


def indicators(df, hora_entrada, hora_apertura, dir_k, norm_n, hold_bars):
    idx = df.index
    close = df["close"]
    openp = df["open"]
    hour = idx.hour
    day_key = idx.normalize()

    # Precio de apertura de la sesión americana, propagado hacia adelante
    # dentro del mismo día (solo usa información ya observada ese día).
    is_open_bar = pd.Series(hour == hora_apertura, index=idx)
    apertura_price_raw = openp.where(is_open_bar)
    apertura_price = apertura_price_raw.groupby(day_key).ffill()

    # Retorno acumulado del día, continuo, en cada barra.
    ret_dia = (close - apertura_price) / apertura_price

    # Única barra de entrada por día (primera vez que hour == hora_entrada).
    is_entry_bar = pd.Series(hour == hora_entrada, index=idx)
    entry_cum = is_entry_bar.groupby(day_key).cumsum()
    is_entry_bar_first = is_entry_bar & (entry_cum == 1)

    ret_entrada = ret_dia.where(is_entry_bar_first)

    # Desviación de los retornos de entrada de las norm_n sesiones previas
    # (excluyendo el día en curso mediante shift(1) sobre la serie diaria).
    daily_ret = ret_entrada.dropna()
    daily_std = daily_ret.rolling(int(norm_n), min_periods=int(norm_n)).std()
    daily_std_prev = daily_std.shift(1)
    std_prev_full = daily_std_prev.reindex(idx)

    ratio = ret_entrada / std_prev_full

    out = pd.DataFrame(
        {
            "apertura_price": apertura_price,
            "ret_dia": ret_dia,
            "ret_entrada": ret_entrada,
            "std_prev": std_prev_full,
            "ratio": ratio,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_entrada, hora_apertura, dir_k, norm_n, hold_bars):
    ind = indicators(df, hora_entrada, hora_apertura, dir_k, norm_n, hold_bars)
    idx = df.index
    hour = idx.hour
    day_key = idx.normalize()

    is_entry_bar = pd.Series(hour == hora_entrada, index=idx)
    entry_cum = is_entry_bar.groupby(day_key).cumsum()
    is_entry_bar_first = is_entry_bar & (entry_cum == 1)

    ret_dia = ind["ret_dia"]
    std_prev = ind["std_prev"]

    cond = (
        is_entry_bar_first
        & (ret_dia > 0)
        & std_prev.notna()
        & (ret_dia > dir_k * std_prev)
    )
    entries = cond.fillna(False).astype(bool)
    entries.name = None

    n = len(df)
    day_codes = pd.factorize(day_key)[0]
    entries_arr = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries_arr)
    hb = int(hold_bars)

    for i in entry_positions:
        day_i = day_codes[i]
        target = i + hb
        limit = min(target, n - 1)
        exit_pos = limit
        j = i + 1
        while j <= limit:
            if day_codes[j] != day_i:
                exit_pos = j
                break
            j += 1
        exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=idx)

    return entries, exits