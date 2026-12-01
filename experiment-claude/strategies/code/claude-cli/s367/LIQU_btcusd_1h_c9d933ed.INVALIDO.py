import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_pos": (0.1, 0.5, "float"),       # umbral de posicion dentro del rango de fin de semana
    "k_ret": (0.005, 0.05, "float"),    # descuento minimo exigido (fraccion, ej 0.02 = 2%)
    "n_tendencia": (20, 150, "int"),    # periodo de la SMA de filtro de tendencia (en barras 1h)
    "hold_max": (12, 72, "int"),        # maximo de barras en la posicion
    "k_stop": (0.5, 3.0, "float"),      # multiplicador de ATR(14) para el stop
}


def _weekend_blocks(df):
    """Calcula, de forma causal, las estadisticas del bloque de fin de semana
    (sabado + domingo + viernes tardio) y el cierre de la ultima barra del
    viernes, propagado hacia adelante solo con informacion ya conocida."""
    idx = df.index
    dow = idx.dayofweek  # lunes=0 ... domingo=6
    hour = idx.hour

    is_fri_close_bar = pd.Series((dow == 4) & (hour == 23), index=idx)
    is_last_sun_bar = pd.Series((dow == 6) & (hour == 23), index=idx)
    # ventana de fin de semana: sabado, domingo y viernes tardio (desde las 20h)
    is_weekend_window = pd.Series(
        (dow == 5) | (dow == 6) | ((dow == 4) & (hour >= 20)), index=idx
    )

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # cierre de la ultima barra del viernes, propagado hacia adelante (causal)
    friday_close = close.where(is_fri_close_bar).ffill()

    # id de bloque de fin de semana: se incrementa cada vez que arranca una
    # nueva racha de barras dentro de la ventana
    win_int = is_weekend_window.astype(int)
    new_block = (win_int == 1) & (win_int.shift(1, fill_value=0) == 0)
    block_id = new_block.cumsum()
    grp = block_id.where(is_weekend_window, -1)

    high_in_win = high.where(is_weekend_window)
    low_in_win = low.where(is_weekend_window)

    weekend_max_high = high_in_win.groupby(grp).cummax().where(is_weekend_window)
    weekend_min_low = low_in_win.groupby(grp).cummin().where(is_weekend_window)

    return (
        is_last_sun_bar,
        is_fri_close_bar,
        is_weekend_window,
        friday_close,
        weekend_max_high,
        weekend_min_low,
    )


def indicators(df, k_pos, k_ret, n_tendencia, hold_max, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    (
        is_last_sun_bar,
        is_fri_close_bar,
        is_weekend_window,
        friday_close,
        weekend_max_high,
        weekend_min_low,
    ) = _weekend_blocks(df)

    rng = weekend_max_high - weekend_min_low
    pos_fds = (close - weekend_min_low) / rng.replace(0.0, np.nan)
    ret_fds = close / friday_close - 1.0

    # SMA de tendencia evaluada en el cierre del viernes (no en el cierre ya
    # descontado del domingo), para no auto-contradecir la señal de descuento
    sma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()
    sma_en_viernes = sma_tendencia.where(is_fri_close_bar).ffill()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(
        {
            "pos_fds": pos_fds,
            "ret_fds": ret_fds,
            "friday_close": friday_close,
            "sma_en_viernes": sma_en_viernes,
            "weekend_min_low": weekend_min_low,
            "weekend_max_high": weekend_max_high,
            "atr14": atr14,
            "is_last_sun_bar": is_last_sun_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_pos, k_ret, n_tendencia, hold_max, k_stop):
    ind = indicators(df, k_pos, k_ret, n_tendencia, hold_max, k_stop)

    close = df["close"].to_numpy()
    pos_fds = ind["pos_fds"].to_numpy()
    ret_fds = ind["ret_fds"].to_numpy()
    friday_close = ind["friday_close"].to_numpy()
    sma_en_viernes = ind["sma_en_viernes"].to_numpy()
    weekend_min_low = ind["weekend_min_low"].to_numpy()
    atr14 = ind["atr14"].to_numpy()
    is_last_sun_bar = ind["is_last_sun_bar"].to_numpy().astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_idx = -1
    entry_friday_close = np.nan
    entry_weekend_min_low = np.nan

    for i in range(n):
        if not in_pos:
            if is_last_sun_bar[i]:
                valid = (
                    not np.isnan(pos_fds[i])
                    and not np.isnan(ret_fds[i])
                    and not np.isnan(sma_en_viernes[i])
                    and not np.isnan(friday_close[i])
                )
                if valid:
                    # el filtro de tendencia se evalua sobre el cierre del
                    # viernes (previo al descuento), no sobre el cierre ya
                    # descontado del domingo: evita que la propia caida del
                    # fin de semana bloquee la condicion de tendencia alcista
                    if (
                        pos_fds[i] <= k_pos
                        and ret_fds[i] <= -k_ret
                        and friday_close[i] > sma_en_viernes[i]
                    ):
                        entries[i] = True
                        in_pos = True
                        entry_idx = i
                        entry_friday_close = friday_close[i]
                        entry_weekend_min_low = weekend_min_low[i]
        else:
            bars_held = i - entry_idx
            exit_now = False

            if close[i] >= entry_friday_close:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif not np.isnan(atr14[i]) and close[i] < (
                entry_weekend_min_low - k_stop * atr14[i]
            ):
                exit_now = True

            if exit_now:
                exits[i] = True
                in_pos = False
                entry_idx = -1
                entry_friday_close = np.nan
                entry_weekend_min_low = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits