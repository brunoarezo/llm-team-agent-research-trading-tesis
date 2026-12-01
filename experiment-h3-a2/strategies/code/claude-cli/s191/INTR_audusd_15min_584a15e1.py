import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "window_start_hour": (16, 23, "int"),
    "atr_n": (5, 50, "int"),
    "entry_atr": (0.3, 3.0, "float"),
    "stop_atr": (0.3, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
}

_WINDOW_BARS = 4  # bloque de iliquidez de rollover = 1 hora en barras de 15min


def _atr(df, atr_n):
    prev_close = df['close'].shift(1)
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - prev_close).abs(),
        (df['low'] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, window_start_hour, atr_n, entry_atr, stop_atr, hold_bars):
    idx = df.index
    hour = idx.hour
    minute = idx.minute

    atr = _atr(df, atr_n)

    # Última barra (ya cerrada) de la ventana de iliquidez: hora window_start_hour:00..:45
    is_window_end = (hour == window_start_hour) & (minute == 45)

    # Apertura de la primera barra de esa misma ventana, _WINDOW_BARS-1 barras atrás
    # (dato pasado, no futuro: shift positivo mira hacia atrás).
    window_open = df['open'].shift(_WINDOW_BARS - 1)
    window_return = df['close'] - window_open

    # ATR calculado con datos ESTRICTAMENTE anteriores a la ventana: se toma el valor
    # del ATR tal y como estaba en la última barra ANTES de que la ventana empezara
    # (window_start_hour-1:45), desplazando el ATR causal _WINDOW_BARS barras atrás.
    atr_pre_window = atr.shift(_WINDOW_BARS)

    window_return_atr = window_return / atr_pre_window.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out['atr'] = atr
    out['is_window_end'] = is_window_end.astype(float)
    out['window_return'] = window_return.where(is_window_end)
    out['atr_pre_window'] = atr_pre_window.where(is_window_end)
    out['window_return_atr'] = window_return_atr.where(is_window_end)
    return out


def generate_signals(df, window_start_hour, atr_n, entry_atr, stop_atr, hold_bars):
    ind = indicators(df, window_start_hour, atr_n, entry_atr, stop_atr, hold_bars)

    # Caída anómala detectada usando solo datos disponibles hasta la última barra
    # (ya materializada) de la ventana de iliquidez.
    setup = ind['is_window_end'].astype(bool) & (ind['window_return_atr'] < -entry_atr)

    # La operación se coloca en la PRIMERA barra POSTERIOR al cierre de la ventana
    # (apertura de Tokio), nunca dentro de la propia ventana. shift(1) es causal:
    # usa la señal de la barra anterior, ya cerrada, para decidir la barra actual.
    entry_signal = setup.shift(1).fillna(False).to_numpy().astype(bool)
    atr_at_entry = ind['atr_pre_window'].shift(1).to_numpy()

    close = df['close'].to_numpy()
    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_stop = (not math.isnan(stop_level)) and (close[i] <= stop_level)
            time_up = bars_in_trade >= hold_bars
            if hit_stop or time_up:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                stop_level = np.nan
                continue

        if (not in_position) and entry_signal[i] and not math.isnan(atr_at_entry[i]):
            entries[i] = True
            in_position = True
            bars_in_trade = 0
            stop_level = close[i] - stop_atr * atr_at_entry[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s