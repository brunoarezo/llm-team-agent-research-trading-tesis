import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),          # dias para el ATR diario usado como normalizador
    "k": (0.15, 1.5, "float"),        # umbral de desplazamiento (en unidades de ATR diario)
    "hora_entrada": (11, 14, "int"),  # hora (ET) de la ventana de mediodia donde se evalua la entrada
    "hold_bars": (2, 12, "int"),      # barras de 15min maximas en la posicion
}


def indicators(df, atr_n, k, hora_entrada, hold_bars):
    idx = df.index
    dates = idx.normalize()

    # --- ATR diario, conocido solo hasta el cierre del dia anterior (sin lookahead) ---
    daily_high = df["high"].groupby(dates).max()
    daily_low = df["low"].groupby(dates).min()
    daily_close = df["close"].groupby(dates).last()
    prev_close = daily_close.shift(1)

    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # el ATR que se usa para el dia D se calcula con datos hasta D-1 (shift(1))
    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)
    atr_per_bar = pd.Series(atr_daily.reindex(dates).to_numpy(), index=idx)

    # --- referencias intradia ---
    session_open = df.groupby(dates)["open"].transform("first")
    bar_num = df.groupby(dates).cumcount()

    # close de la barra que cierra 30 minutos despues de la apertura (segunda barra de 15min,
    # bar_num == 1). Antes de que esa barra cierre el valor es NaN; a partir de ahi se mantiene
    # constante el resto de la sesion (ffill solo hacia adelante, sin cruzar dias).
    move_close_raw = df["close"].where(bar_num == 1)
    move_close_known = move_close_raw.groupby(dates).ffill()

    open_move = (move_close_known - session_open) / atr_per_bar.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["session_open"] = session_open
    out["bar_num"] = bar_num.astype(float)
    out["atr_daily"] = atr_per_bar
    out["open_move"] = open_move
    return out


def generate_signals(df, atr_n, k, hora_entrada, hold_bars):
    ind = indicators(df, atr_n, k, hora_entrada, hold_bars)
    idx = df.index
    dates = idx.normalize()
    n = len(df)

    # primera barra de cada dia cuya hora ya alcanzo la ventana de mediodia
    hour_flag = pd.Series(idx.hour >= hora_entrada, index=idx)
    cum_in_day = hour_flag.groupby(dates).cumsum()
    entry_hour_bar = hour_flag & (cum_in_day == 1)

    open_move = ind["open_move"]
    entries = entry_hour_bar & open_move.notna() & (open_move < -k)

    exits = pd.Series(False, index=idx)
    close = df["close"].to_numpy()
    session_open_arr = ind["session_open"].to_numpy()
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        target = session_open_arr[pos]
        last_possible = min(pos + hold_bars, n - 1)
        exit_pos = last_possible
        for j in range(pos + 1, last_possible + 1):
            if close[j] >= target:
                exit_pos = j
                break
        if exit_pos > pos:
            exits.iloc[exit_pos] = True
        elif n - 1 > pos:
            exits.iloc[pos + 1] = True

    return entries, exits