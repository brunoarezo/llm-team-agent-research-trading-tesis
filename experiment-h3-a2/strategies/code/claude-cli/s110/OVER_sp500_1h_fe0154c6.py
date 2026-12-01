import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (8, 11, "int"),
    "hora_cierre": (14, 17, "int"),
    "cierre_debil_pct": (0.25, 0.55, "float"),
    "vol_mult": (1.3, 3.0, "float"),
    "hold_bars": (1, 4, "int"),
}


def _sesion_stats(df, hora_apertura, hora_cierre):
    """Para cada barra, calcula: si es la barra de cierre de sesion, y en
    ese caso la posicion del cierre dentro del rango de la sesion diurna
    (hora_apertura..hora_cierre del mismo dia calendario) y el rango total
    de esa sesion. Todo usando solo barras ya cerradas (la propia barra
    incluida, nada posterior)."""
    idx = df.index
    hours = idx.hour
    dates = idx.normalize()

    in_session = (hours >= hora_apertura) & (hours <= hora_cierre)
    is_close_bar = in_session & (hours == hora_cierre)

    day_code = dates.values.astype("datetime64[D]").astype(np.int64)

    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    n = len(df)

    pos_in_range = np.full(n, np.nan)
    rango_sesion = np.full(n, np.nan)

    cur_day = None
    cur_high = -np.inf
    cur_low = np.inf

    for i in range(n):
        if in_session[i]:
            if cur_day != day_code[i]:
                cur_day = day_code[i]
                cur_high = -np.inf
                cur_low = np.inf
            cur_high = max(cur_high, high[i])
            cur_low = min(cur_low, low[i])
            if is_close_bar[i]:
                rng = cur_high - cur_low
                rango_sesion[i] = rng
                if rng > 0:
                    pos_in_range[i] = (close[i] - cur_low) / rng
                else:
                    pos_in_range[i] = 0.5
        else:
            # fuera de sesion: reinicia acumulador para el proximo dia
            if cur_day is not None:
                cur_day = None
                cur_high = -np.inf
                cur_low = np.inf

    return (
        pd.Series(is_close_bar, index=idx),
        pd.Series(pos_in_range, index=idx),
        pd.Series(rango_sesion, index=idx),
    )


def _reopen_bar_flags(df, hora_apertura, hold_bars):
    """Marca, para cada dia, la barra que es la 'hold_bars'-esima barra en
    sesion (contando desde la barra de apertura como la 1a) usando solo
    informacion presente/pasada (conteo secuencial hacia adelante)."""
    idx = df.index
    hours = idx.hour
    dates = idx.normalize()
    day_code = dates.values.astype("datetime64[D]").astype(np.int64)
    n = len(df)

    is_target = np.zeros(n, dtype=bool)
    cur_day = None
    counter = 0
    started = False

    for i in range(n):
        h = hours[i]
        if h == hora_apertura:
            cur_day = day_code[i]
            counter = 1
            started = True
        elif started and cur_day == day_code[i] and h > hora_apertura:
            counter += 1
        else:
            if cur_day != day_code[i]:
                started = False
                counter = 0
            continue

        if started and cur_day == day_code[i] and counter == hold_bars:
            is_target[i] = True

    return pd.Series(is_target, index=idx)


def indicators(df, hora_apertura, hora_cierre, cierre_debil_pct, vol_mult, hold_bars):
    is_close_bar, pos_in_range, rango_sesion = _sesion_stats(df, hora_apertura, hora_cierre)

    # media movil del rango de sesion, calculada solo sobre valores ya
    # observados (rango_sesion tiene NaN salvo en barras de cierre), usando
    # shift(1) para no incluir el rango del propio dia que se esta evaluando.
    rango_valido = rango_sesion.ffill()
    media_rango = rango_valido.shift(1).rolling(20, min_periods=5).mean()

    reopen_target = _reopen_bar_flags(df, hora_apertura, hold_bars)

    out = pd.DataFrame(index=df.index)
    out["is_close_bar"] = is_close_bar.astype(float)
    out["pos_in_range"] = pos_in_range
    out["rango_sesion"] = rango_sesion
    out["media_rango_20"] = media_rango
    out["reopen_target"] = reopen_target.astype(float)
    return out


def generate_signals(df, hora_apertura, hora_cierre, cierre_debil_pct, vol_mult, hold_bars):
    ind = indicators(df, hora_apertura, hora_cierre, cierre_debil_pct, vol_mult, hold_bars)

    is_close_bar = ind["is_close_bar"] > 0.5
    pos_in_range = ind["pos_in_range"]
    rango_sesion = ind["rango_sesion"]
    media_rango = ind["media_rango_20"]
    reopen_target = ind["reopen_target"] > 0.5

    cierre_debil = pos_in_range < cierre_debil_pct
    no_extremo = rango_sesion <= (vol_mult * media_rango)

    entries = is_close_bar & cierre_debil & no_extremo & media_rango.notna()
    entries = entries.fillna(False)

    exits = reopen_target.copy()
    exits = exits.fillna(False)

    # Salida forzosa: si hay una entrada y no se ha marcado salida en las
    # siguientes 24 barras, forzar cierre en la barra 24.
    n = len(df)
    entries_arr = entries.to_numpy()
    exits_arr = exits.to_numpy().copy()

    open_since = None
    for i in range(n):
        if open_since is not None:
            if exits_arr[i]:
                open_since = None
            elif i - open_since >= 24:
                exits_arr[i] = True
                open_since = None
        if entries_arr[i] and open_since is None:
            open_since = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits