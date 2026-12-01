import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# IDEA: Continuacion de la ruptura del rango de la sesion asiatica/nocturna
# del NASDAQ (NDX) en la apertura de EE.UU. Solo largo.
# Timeframe: 30min
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "anchura_max":   (0.3, 1.5, "float"),   # ancho max. del rango nocturno, en veces el ATR diario medio
    "atr_n":         (5, 30, "int"),        # dias para el ATR diario medio (usado con retardo de 1 dia)
    "ventana_barras": (1, 8, "int"),        # barras de 30min desde la apertura del contado en las que vale el quiebre
    "buffer_atr":    (0.0, 1.0, "float"),   # colchon (en ATR intradia) bajo el maximo nocturno para la salida por falso quiebre
    "hold_max":      (2, 20, "int"),        # barras maximas en la posicion
}

# --- Constantes fijas de calendario / ventanas tecnicas (no son parametros libres) ---
_REGULAR_OPEN = pd.Timestamp("13:30").time()   # apertura sesion de contado (UTC aprox.)
_REGULAR_CLOSE = pd.Timestamp("22:00").time()  # cierre sesion de contado (UTC aprox.)
_ATR_INTRADAY_PERIOD = 14                      # periodo fijo (barras de 30min) para el ATR intradia


def _session_ids(idx):
    """
    Etiqueta cada barra con el 'dia de sesion' al que pertenece: las barras
    nocturnas (>=22:00) se asignan al dia SIGUIENTE (la sesion de contado que
    van a preceder); las barras nocturnas tempranas (<13:30) y las de la
    sesion de contado se asignan al dia calendario en curso. La etiqueta se
    calcula solo a partir del timestamp de la propia barra, sin informacion
    futura.
    """
    time_of_day = idx.time
    base_date = pd.Series(idx.normalize(), index=idx)
    late_mask = time_of_day >= _REGULAR_CLOSE
    session_id = base_date.copy()
    session_id[late_mask] = base_date[late_mask] + pd.Timedelta(days=1)
    return session_id


def _build(df, anchura_max, atr_n, ventana_barras, buffer_atr, hold_max):
    idx = df.index
    time_of_day = idx.time

    regular_mask = pd.Series(
        (time_of_day >= _REGULAR_OPEN) & (time_of_day < _REGULAR_CLOSE), index=idx
    )
    overnight_mask = ~regular_mask

    session_id = _session_ids(idx)

    # --- Rango nocturno: max/min ACUMULADO (causal) dentro de cada sesion,
    # solo con barras nocturnas. cummax/cummin con NaN en las barras de la
    # sesion de contado se "congela" en el ultimo valor nocturno conocido
    # (skipna=True por defecto), por lo que durante toda la sesion de contado
    # el valor es constante e igual al rango nocturno YA CERRADO. ---
    oh = df["high"].where(overnight_mask)
    ol = df["low"].where(overnight_mask)
    overnight_high = oh.groupby(session_id).cummax()
    overnight_low = ol.groupby(session_id).cummin()
    overnight_width = overnight_high - overnight_low

    # --- ATR diario medio, usando SOLO dias de sesion de contado ya
    # cerrados. Se construye una serie a nivel-dia y se desplaza 1 dia antes
    # de proyectarla sobre las barras intradia, de modo que el valor
    # utilizable en el dia D solo depende de dias < D. ---
    daily_high = df["high"].where(regular_mask).groupby(session_id).max()
    daily_low = df["low"].where(regular_mask).groupby(session_id).min()
    daily_range = daily_high - daily_low
    atr_daily_roll = daily_range.rolling(atr_n, min_periods=atr_n).mean()
    atr_daily_avg_by_day = atr_daily_roll.shift(1)  # solo dias estrictamente anteriores
    atr_daily_avg = session_id.map(atr_daily_avg_by_day)

    # --- ATR intradia (causal, rolling hacia atras) ---
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_intraday = tr.rolling(_ATR_INTRADAY_PERIOD, min_periods=_ATR_INTRADAY_PERIOD).mean()

    # --- Numero de barra dentro de la sesion de contado (0 = primera barra) ---
    regular_bar_num = pd.Series(np.nan, index=idx)
    reg_idx = idx[regular_mask]
    if len(reg_idx) > 0:
        regular_bar_num.loc[reg_idx] = (
            df.loc[reg_idx].groupby(session_id.loc[reg_idx]).cumcount().astype(float)
        )

    return {
        "regular_mask": regular_mask,
        "session_id": session_id,
        "overnight_high": overnight_high,
        "overnight_low": overnight_low,
        "overnight_width": overnight_width,
        "atr_daily_avg": atr_daily_avg,
        "atr_intraday": atr_intraday,
        "regular_bar_num": regular_bar_num,
    }


def indicators(df, anchura_max, atr_n, ventana_barras, buffer_atr, hold_max):
    b = _build(df, anchura_max, atr_n, ventana_barras, buffer_atr, hold_max)
    out = pd.DataFrame(
        {
            "overnight_high": b["overnight_high"],
            "overnight_low": b["overnight_low"],
            "overnight_width": b["overnight_width"],
            "atr_daily_avg": b["atr_daily_avg"],
            "atr_intraday": b["atr_intraday"],
            "regular_bar_num": b["regular_bar_num"],
        },
        index=df.index,
    )
    return out


def generate_signals(df, anchura_max, atr_n, ventana_barras, buffer_atr, hold_max):
    b = _build(df, anchura_max, atr_n, ventana_barras, buffer_atr, hold_max)

    regular_mask = b["regular_mask"]
    session_id = b["session_id"]
    overnight_high = b["overnight_high"]
    overnight_width = b["overnight_width"]
    atr_daily_avg = b["atr_daily_avg"]
    atr_intraday = b["atr_intraday"]
    regular_bar_num = b["regular_bar_num"]

    # --- Filtro de contexto: rango nocturno no anormalmente ancho ---
    width_ok = overnight_width < (anchura_max * atr_daily_avg)

    # --- Ventana de entrada: primeras `ventana_barras` barras de la sesion de contado ---
    window_ok = regular_bar_num < ventana_barras

    # --- Quiebre alcista del maximo nocturno ---
    breakout_raw = regular_mask & window_ok & width_ok & (df["close"] > overnight_high)
    breakout_raw = breakout_raw.fillna(False)

    # --- Una sola entrada por dia: quedarse solo con la primera barra True del dia ---
    first_breakout = breakout_raw & (breakout_raw.groupby(session_id).cumsum() == 1)
    entries = first_breakout.fillna(False).astype(bool)

    # --- Salida (a): falso quiebre, reabsorcion por debajo de max nocturno - buffer*ATR intradia ---
    false_breakout_exit = regular_mask & (
        df["close"] < (overnight_high - buffer_atr * atr_intraday)
    )
    false_breakout_exit = false_breakout_exit.fillna(False)

    # --- Salida (b): cierre de la sesion de contado del mismo dia (ultima barra regular) ---
    last_regular_time = (
        pd.Timestamp.combine(pd.Timestamp.today(), _REGULAR_CLOSE) - pd.Timedelta(minutes=30)
    ).time()
    day_close_exit = regular_mask & (pd.Series(df.index.time, index=df.index) == last_regular_time)

    # --- Salida (c): numero maximo de barras en la posicion ---
    pos = pd.Series(np.arange(len(df)), index=df.index)
    entry_pos = pos.where(entries)
    last_entry_pos = entry_pos.groupby(session_id).ffill()
    bars_since_entry = pos - last_entry_pos
    hold_exit = (bars_since_entry >= hold_max) & last_entry_pos.notna()

    exits = (false_breakout_exit | day_close_exit | hold_exit).fillna(False).astype(bool)

    return entries, exits