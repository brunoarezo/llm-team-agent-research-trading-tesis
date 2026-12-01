import numpy as np
import pandas as pd

PARAM_SPACE = {
    "block_bars": (4, 16, "int"),
    "ret_mult": (0.5, 2.5, "float"),
    "vol_lookback": (20, 100, "int"),
    "hold_bars": (4, 20, "int"),
}


def _block_return(df, block_bars):
    # retorno acumulado del bloque de block_bars barras cerradas terminando en la barra actual
    close = df["close"]
    return close / close.shift(block_bars) - 1.0


def _block_tick_volume(df, block_bars):
    return df["volume"].rolling(block_bars).sum()


def _block_high(df, block_bars):
    return df["high"].rolling(block_bars).max()


def _block_low(df, block_bars):
    return df["low"].rolling(block_bars).min()


def indicators(df, block_bars, ret_mult, vol_lookback, hold_bars):
    close = df["close"]

    block_ret = _block_return(df, block_bars)
    block_vol = _block_tick_volume(df, block_bars)
    block_high = _block_high(df, block_bars)
    block_low = _block_low(df, block_bars)
    block_range = (block_high - block_low).replace(0, np.nan)

    # umbral de volatilidad de bloques equivalentes: desviación típica de retornos
    # de bloques no solapados aproximada usando una ventana móvil de vol_lookback
    # barras sobre la propia serie de retornos de bloque (ya desplazada correctamente,
    # solo usa datos hasta la barra actual)
    block_ret_std = block_ret.rolling(vol_lookback, min_periods=block_bars).std()

    # mediana de volumen de bloques equivalentes en los últimos 30 bloques
    block_vol_median30 = block_vol.rolling(30, min_periods=5).median()

    # posición del cierre dentro del rango del bloque (0 = mínimo, 1 = máximo)
    close_pos_in_block = (close - block_low) / block_range

    out = pd.DataFrame(index=df.index)
    out["block_ret"] = block_ret
    out["block_ret_std"] = block_ret_std
    out["block_vol"] = block_vol
    out["block_vol_median30"] = block_vol_median30
    out["block_high"] = block_high
    out["block_low"] = block_low
    out["close_pos_in_block"] = close_pos_in_block
    return out


def generate_signals(df, block_bars, ret_mult, vol_lookback, hold_bars):
    close = df["close"]
    ind = indicators(df, block_bars, ret_mult, vol_lookback, hold_bars)

    cond_ret = ind["block_ret"] > (ret_mult * ind["block_ret_std"])
    cond_ret = cond_ret & (ind["block_ret"] > 0)
    cond_vol = ind["block_vol"] > ind["block_vol_median30"]
    cond_pos = ind["close_pos_in_block"] > (2.0 / 3.0)

    valid = ind["block_ret_std"].notna() & ind["block_vol_median30"].notna() & ind["close_pos_in_block"].notna()

    entries = cond_ret & cond_vol & cond_pos & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    low_vals = ind["block_low"].to_numpy()
    close_vals = close.to_numpy()

    in_position = False
    position_entry_i = -1
    entry_block_low = np.nan

    exits_arr = np.zeros(n, dtype=bool)
    entries_arr = entries.to_numpy().copy()

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                position_entry_i = i
                entry_block_low = low_vals[i]
        else:
            bars_held = i - position_entry_i
            invalidated = close_vals[i] < entry_block_low
            timed_out = bars_held >= hold_bars
            if invalidated or timed_out:
                exits_arr[i] = True
                in_position = False
                # evitar reentrada en la misma barra de salida
                entries_arr[i] = False

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits