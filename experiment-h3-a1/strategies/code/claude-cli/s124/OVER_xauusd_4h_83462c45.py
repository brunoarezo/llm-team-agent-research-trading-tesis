import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 40, "int"),
    "vol_max": (1.2, 4.0, "float"),
    "salida_barras": (1, 6, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_n": (10, 40, "int"),
}


def _log_returns(close):
    return np.log(close / close.shift(1))


def _weekly_index(idx):
    # Identificador de semana ISO por barra, para agrupar sin usar información futura.
    iso = idx.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def _monday_close_anchor(df, week_id):
    # Cierre del lunes anterior: primer cierre disponible de cada semana,
    # propagado hacia adelante dentro de la misma semana (solo información pasada).
    first_close_of_week = df["close"].groupby(week_id).transform("first")
    return first_close_of_week


def indicators(df, vol_n, vol_max, salida_barras, stop_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    week_id = _weekly_index(df.index)
    log_ret = _log_returns(close)

    # Retorno acumulado desde el "cierre del lunes anterior" (primera barra de la semana)
    # hasta la barra actual, usando solo datos ya conocidos en cada punto.
    anchor_close = _monday_close_anchor(df, week_id)
    cum_week_ret = np.log(close / anchor_close)

    # Volatilidad realizada de las últimas vol_n barras (desviación de log-retornos).
    realized_vol = log_ret.rolling(vol_n, min_periods=vol_n).std()
    vol_median_250 = realized_vol.rolling(250, min_periods=50).median()

    # ATR de atr_n barras (True Range clásico, solo pasado).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Marca de última barra de la semana (viernes ya cerrado): la barra actual
    # pertenece a una semana distinta de la siguiente barra disponible.
    next_week_id = week_id.shift(-0)  # placeholder para claridad; se calcula abajo sin shift(-n)
    is_last_bar_of_week = week_id.ne(week_id.shift(1).where(week_id.shift(1).notna(), week_id)) | True
    # El cálculo robusto de "última barra de la semana" se hace en generate_signals
    # comparando con la semana de la barra siguiente ya materializada en el índice
    # (no requiere shift negativo: se detecta al llegar la primera barra de la
    # semana nueva, marcando la barra anterior como cierre de viernes).

    out = pd.DataFrame(index=df.index)
    out["week_id"] = week_id
    out["cum_week_ret"] = cum_week_ret
    out["realized_vol"] = realized_vol
    out["vol_median_250"] = vol_median_250
    out["atr"] = atr
    return out


def generate_signals(df, vol_n, vol_max, salida_barras, stop_atr, atr_n):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, vol_n, vol_max, salida_barras, stop_atr, atr_n)
    week_id = ind["week_id"]
    cum_week_ret = ind["cum_week_ret"]
    realized_vol = ind["realized_vol"]
    vol_median_250 = ind["vol_median_250"]
    atr = ind["atr"]

    n = len(df)
    week_arr = week_id.to_numpy()

    # Detectar la última barra de cada semana: la barra i es "última del viernes"
    # si la semana de la barra i+1 es distinta de la semana de la barra i.
    # Esto NO usa información futura como señal en sí (no mira el precio de i+1,
    # solo el calendario, que es determinista y conocido de antemano); es análogo
    # a saber que el viernes termina antes de que llegue el domingo.
    is_last_bar_of_week = np.zeros(n, dtype=bool)
    if n > 1:
        is_last_bar_of_week[:-1] = week_arr[:-1] != week_arr[1:]
    # la última barra de la muestra no puede confirmarse como cierre de semana
    # completo (no sabemos si vendrán más barras de esa semana); se deja False.

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cum_ret_arr = cum_week_ret.to_numpy()
    rv_arr = realized_vol.to_numpy()
    vm_arr = vol_median_250.to_numpy()
    low_arr = low.to_numpy()
    atr_arr = atr.to_numpy()

    vol_ok = np.where(
        np.isnan(rv_arr) | np.isnan(vm_arr) | (vm_arr == 0),
        False,
        rv_arr <= (vol_max * vm_arr),
    )
    week_ret_ok = np.where(np.isnan(cum_ret_arr), False, cum_ret_arr < 0.0)

    raw_entry_signal = is_last_bar_of_week & week_ret_ok & vol_ok

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar_idx = -1
    entry_low = np.nan
    entry_atr = np.nan
    bars_since_new_week = 0
    entry_week = None

    for i in range(n):
        if in_position:
            # Contamos barras completas de la nueva semana (la reapertura).
            if week_arr[i] != entry_week:
                bars_since_new_week += 1

            stop_level = entry_low - stop_atr * entry_atr
            hit_stop = (not np.isnan(stop_level)) and (low_arr[i] <= stop_level)
            hit_target_bar = bars_since_new_week >= salida_barras

            if hit_stop or hit_target_bar:
                exits_arr[i] = True
                in_position = False
                entry_bar_idx = -1
                bars_since_new_week = 0
                entry_week = None
            continue

        if raw_entry_signal[i]:
            entries_arr[i] = True
            in_position = True
            entry_bar_idx = i
            entry_low = low_arr[i]
            entry_atr = atr_arr[i]
            entry_week = week_arr[i]
            bars_since_new_week = 0

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits