import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "or_bars": (1, 6, "int"),
    "brk_mult": (0.0, 2.0, "float"),
    "vol_mult": (0.5, 3.0, "float"),
    "hold_bars": (1, 12, "int"),
}

ATR_PERIOD = 14
VOL_AVG_WINDOW = 20


def _session_scaffold(df, or_bars):
    # Fecha (sin hora) de cada barra: agrupa las barras por sesion/dia.
    date_key = pd.Series(df.index.normalize(), index=df.index)

    # Posicion de la barra dentro de su sesion (0 = primera barra del dia).
    # cumcount solo cuenta filas del MISMO grupo ya vistas (pasado/presente),
    # nunca necesita saber cuantas barras tendra el dia en total.
    pos_in_day = df.groupby(date_key).cumcount()
    is_session_start = pos_in_day == 0

    # --- Numero "tipico" de barras por sesion, estimado SOLO con dias ---
    # --- anteriores ya completados (jamas con el dia en curso). ---------
    bars_per_date = df.groupby(date_key).size()  # una fila por fecha distinta
    # mediana expansiva desplazada UNA fecha hacia atras: para la fecha k
    # solo usa el tamano de las fechas 0..k-1, estrictamente pasadas.
    expected_bars = bars_per_date.expanding().median().shift(1)
    expected_bars_row = date_key.map(expected_bars)

    # Ultima barra de la sesion = la posicion alcanza el numero tipico de
    # barras de sesiones PASADAS menos uno. Si no hay historia previa (primer
    # dia del dataset) no se fuerza cierre por fin de sesion; la salida por
    # hold_bars o por ruptura fallida sigue vigente igualmente ese dia.
    is_session_end = pd.Series(False, index=df.index)
    valid_expected = expected_bars_row.notna()
    is_session_end.loc[valid_expected] = (
        pos_in_day[valid_expected].to_numpy()
        >= (expected_bars_row[valid_expected].to_numpy() - 1)
    )

    range_formed = pos_in_day >= or_bars

    running_max_high = df.groupby(date_key)["high"].cummax()
    running_min_low = df.groupby(date_key)["low"].cummin()

    or_high_raw = running_max_high.where(pos_in_day == (or_bars - 1))
    or_low_raw = running_min_low.where(pos_in_day == (or_bars - 1))

    or_high = or_high_raw.groupby(date_key).ffill()
    or_low = or_low_raw.groupby(date_key).ffill()

    return date_key, pos_in_day, is_session_start, is_session_end, range_formed, or_high, or_low


def indicators(df, or_bars, brk_mult, vol_mult, hold_bars):
    (date_key, pos_in_day, is_session_start, is_session_end,
     range_formed, or_high, or_low) = _session_scaffold(df, or_bars)

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean()

    avg_volume = df["volume"].rolling(VOL_AVG_WINDOW, min_periods=VOL_AVG_WINDOW).mean()
    volume_ratio = df["volume"] / avg_volume

    breakout_level = or_high + brk_mult * atr

    out = pd.DataFrame(index=df.index)
    out["pos_in_day"] = pos_in_day.astype(float)
    out["is_session_start"] = is_session_start.astype(float)
    out["is_session_end"] = is_session_end.astype(float)
    out["range_formed"] = range_formed.astype(float)
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["atr"] = atr
    out["avg_volume"] = avg_volume
    out["volume_ratio"] = volume_ratio
    out["breakout_level"] = breakout_level
    return out


def generate_signals(df, or_bars, brk_mult, vol_mult, hold_bars):
    ind = indicators(df, or_bars, brk_mult, vol_mult, hold_bars)

    close = df["close"].to_numpy()
    volume = df["volume"].to_numpy()
    or_high = ind["or_high"].to_numpy()
    atr = ind["atr"].to_numpy()
    avg_volume = ind["avg_volume"].to_numpy()
    breakout_level = ind["breakout_level"].to_numpy()
    range_formed = ind["range_formed"].to_numpy().astype(bool)
    is_session_end = ind["is_session_end"].to_numpy().astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        was_in_position = in_position

        if was_in_position:
            bars_held = i - entry_idx
            cond_time = bars_held >= hold_bars
            cond_fail = (not math.isnan(or_high[i])) and (close[i] < or_high[i])
            cond_session_end = bool(is_session_end[i])
            if cond_time or cond_fail or cond_session_end:
                exits[i] = True
                in_position = False
                entry_idx = -1
        else:
            # No se abren posiciones nuevas en la barra estimada como
            # ultima de la sesion: no quedaria barra siguiente en el mismo
            # dia para cerrarla y se evita el arrastre overnight.
            valid = (
                bool(range_formed[i])
                and not bool(is_session_end[i])
                and not math.isnan(or_high[i])
                and not math.isnan(atr[i])
                and not math.isnan(avg_volume[i])
            )
            if valid:
                breakout_cond = close[i] > breakout_level[i]
                volume_cond = volume[i] > (vol_mult * avg_volume[i])
                if breakout_cond and volume_cond:
                    entries[i] = True
                    in_position = True
                    entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits