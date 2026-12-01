import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "umbral_cesion": (0.3, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_horas": (2, 10, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def _tokyo_session_close_return(df, hora_entrada):
    # Retorno acumulado desde el cierre de la sesion de Tokio previa hasta
    # cada barra. Se identifica el "cierre de Tokio" como la ultima barra
    # horaria antes de las 18:00 (hora servidor, inicio aproximado del tramo
    # posterior al cierre americano) de cada dia. Todo con datos ya cerrados.
    idx = df.index
    hours = idx.hour
    # Marca el cierre de Tokio: ultima barra con hora < 15 (~cierre de Tokio,
    # antes de la ventana nocturna que empieza en hora_entrada)
    is_tokyo_close_candidate = hours < 15
    tokyo_close = df["close"].where(is_tokyo_close_candidate).ffill()
    # El "dia de referencia" del cierre de Tokio se propaga hacia adelante;
    # usamos solo datos ya conocidos (ffill, no bfill).
    ret = (df["close"] - tokyo_close) / tokyo_close
    return ret


def indicators(df, hora_entrada, umbral_cesion, atr_n, hold_horas, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    session_ret = _tokyo_session_close_return(df, hora_entrada)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["session_return"] = session_ret
    out["session_return_atr_units"] = session_ret * close / atr.replace(0, np.nan)
    out["is_entry_hour"] = (df.index.hour == hora_entrada).astype(int)
    return out


def generate_signals(df, hora_entrada, umbral_cesion, atr_n, hold_horas, stop_atr):
    ind = indicators(df, hora_entrada, umbral_cesion, atr_n, hold_horas, stop_atr)

    hours = df.index.hour
    is_entry_hour = hours == hora_entrada

    atr = ind["atr"]
    session_ret = ind["session_return"]
    close = df["close"]

    # Umbral de cesion en unidades de retorno (ATR relativo al precio),
    # evaluado con datos ya cerrados de la barra actual.
    atr_pct = atr / close.replace(0, np.nan)
    cesion_condition = session_ret < (-umbral_cesion * atr_pct)

    entries = (is_entry_hour & cesion_condition).fillna(False)

    # --- Salida ---
    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_price = pd.Series(np.nan, index=df.index)

    entry_idx_list = np.where(entries.values)[0]
    hours_arr = hours.values

    active_entry_price = np.nan
    active_entry_pos = -1
    bars_since_entry = -1

    exits_arr = np.zeros(n, dtype=bool)

    pos = 0
    in_trade = False
    entry_price_val = np.nan
    entry_bar = -1
    tokyo_open_bar = -1
    hold_count = 0

    entries_arr = entries.values
    close_arr = close.values
    atr_arr = atr.values
    low_arr = df["low"].values

    for i in range(n):
        if not in_trade and entries_arr[i]:
            in_trade = True
            entry_price_val = close_arr[i]
            entry_bar = i
            tokyo_open_bar = -1
            hold_count = 0
            continue

        if in_trade:
            # Detectar apertura de Tokio del dia siguiente: primera barra
            # con hora >= 15 despues de haber pasado medianoche desde la
            # entrada (aqui aproximamos: primera barra con hora en el rango
            # de apertura de Tokio, hora 0-2, tras la entrada).
            h = hours_arr[i]
            if tokyo_open_bar == -1 and i > entry_bar and 0 <= h <= 2:
                tokyo_open_bar = i

            if tokyo_open_bar != -1:
                hold_count = i - tokyo_open_bar

            # Stop opcional
            stop_hit = False
            if not np.isnan(atr_arr[entry_bar]):
                stop_level = entry_price_val - stop_atr * atr_arr[entry_bar]
                if low_arr[i] <= stop_level:
                    stop_hit = True

            time_exit = tokyo_open_bar != -1 and hold_count >= hold_horas

            if stop_hit or time_exit:
                exits_arr[i] = True
                in_trade = False
                entry_bar = -1
                tokyo_open_bar = -1
                hold_count = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits