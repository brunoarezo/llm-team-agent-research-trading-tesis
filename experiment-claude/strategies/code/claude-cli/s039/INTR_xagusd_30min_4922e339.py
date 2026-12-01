import pandas as pd
import numpy as np

# --- Estrategia: arrastre del fixing de Londres en plata hacia el cierre americano ---
# Tesis: en la ventana horaria del fixing de Londres (mercado físico, órdenes de
# tamaño no discrecional) la plata -por su menor profundidad relativa frente al oro-
# deja una huella direccional que el dealer que absorbe el flujo tarda horas en
# desarmar. Si el bloque de barras del fixing cierra con retorno positivo y
# "grande" respecto al rango verdadero reciente, se entra en la barra siguiente
# al cierre del bloque y se mantiene un número fijo de barras o hasta el cierre
# de la sesión americana, lo que ocurra antes.

PARAM_SPACE = {
    "hora_ini": (6, 16, "int"),     # hora de inicio del bloque de fixing de Londres
    "n_bloque": (1, 6, "int"),      # nº de barras de 30min que componen el bloque
    "k": (0.3, 3.0, "float"),       # múltiplo del ATR de referencia exigido al retorno del bloque
    "atr_n": (5, 30, "int"),        # nº de barras para el rango verdadero medio (ATR)
    "hold_bars": (2, 20, "int"),    # barras máximas de permanencia tras la entrada
}

# Hora aproximada de cierre de la sesión americana en la referencia horaria del
# dataset. Es un límite estructural de la sesión, no un parámetro libre de la
# estrategia, por lo que no forma parte de PARAM_SPACE.
US_CLOSE_HOUR = 21


def indicators(df, hora_ini, n_bloque, k, atr_n, hold_bars):
    idx = df.index
    minutes = idx.hour * 60 + idx.minute
    start_min = int(hora_ini) * 60
    end_min = start_min + int(n_bloque) * 30

    is_block = pd.Series((minutes >= start_min) & (minutes < end_min), index=idx)
    dates = pd.Series(idx.date, index=idx)

    # Rango verdadero causal (usa solo la barra actual y la previa, nunca futuras)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(int(atr_n), min_periods=int(atr_n)).mean()

    # Retorno del bloque de fixing, calculado únicamente con las barras del propio
    # bloque (todas ellas ya cerradas y anteriores a la barra de disparo)
    block_open = df["open"].where(is_block)
    block_close = df["close"].where(is_block)
    block_count = is_block.groupby(dates).transform("sum")

    grp_open = block_open.groupby(dates).transform("first")
    grp_close = block_close.groupby(dates).transform("last")
    block_return_raw = (grp_close - grp_open).where(block_count == int(n_bloque))

    # Barra disparadora = primera barra tras el cierre del bloque, ese mismo día
    is_trigger = pd.Series((minutes >= end_min) & (~is_block), index=idx)
    prev_is_trigger = is_trigger.groupby(dates).shift(1).fillna(False).astype(bool)
    is_first_trigger = is_trigger & (~prev_is_trigger)

    # El valor del bloque, ya conocido por completo, se propaga (ffill, hacia
    # adelante en el tiempo) hasta la barra de disparo y se aísla solo ahí.
    block_return = block_return_raw.groupby(dates).ffill().where(is_first_trigger)
    # El ATR de referencia es el vigente en la barra previa a la de disparo
    # (última barra del bloque): shift(1) es un retraso, no una fuga de futuro.
    atr_ref = atr.shift(1).where(is_first_trigger)

    out = pd.DataFrame(index=idx)
    out["block_return"] = block_return
    out["atr_ref"] = atr_ref
    out["threshold"] = k * atr_ref
    out["is_first_trigger"] = is_first_trigger.astype(float)
    return out


def generate_signals(df, hora_ini, n_bloque, k, atr_n, hold_bars):
    ind = indicators(df, hora_ini, n_bloque, k, atr_n, hold_bars)
    idx = df.index
    n = len(idx)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    cond = (
        (ind["is_first_trigger"] > 0.5)
        & ind["block_return"].notna()
        & ind["atr_ref"].notna()
        & (ind["block_return"] > 0)
        & (ind["block_return"] > ind["threshold"])
    )
    entries.loc[cond] = True

    minutes = idx.hour * 60 + idx.minute
    dates = pd.Series(idx.date, index=idx)
    us_close_min = US_CLOSE_HOUR * 60

    is_session_close = pd.Series(minutes >= us_close_min, index=idx)
    prev_is_close = is_session_close.groupby(dates).shift(1).fillna(False).astype(bool)
    first_close_bar = is_session_close & (~prev_is_close)

    pos_array = np.arange(n)
    date_arr = np.array(idx.date)
    entry_positions = pos_array[entries.values]
    close_positions = pos_array[first_close_bar.values]

    for entry_pos in entry_positions:
        entry_date = date_arr[entry_pos]
        same_day_close = close_positions[date_arr[close_positions] == entry_date]
        same_day_close = same_day_close[same_day_close > entry_pos]

        target_by_hold = entry_pos + int(hold_bars)
        candidates = [target_by_hold]
        if len(same_day_close) > 0:
            candidates.append(same_day_close[0])

        exit_pos = min(candidates)
        exit_pos = min(exit_pos, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits