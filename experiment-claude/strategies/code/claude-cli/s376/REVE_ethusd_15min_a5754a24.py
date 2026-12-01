import pandas as pd
import numpy as np

PARAM_SPACE = {
    "look_len": (10, 60, "int"),
    "pct_pico": (0.55, 0.97, "float"),
    "k_caida": (0.2, 3.0, "float"),
    "k_stop": (0.5, 4.0, "float"),
    "hold_max": (2, 30, "int"),
}

_ATR_LEN = 14


def indicators(df, look_len, pct_pico, k_caida, k_stop, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    roll_std = ret.rolling(look_len).std()
    vol_rank = volume.rolling(look_len).rank(pct=True)
    vol_median = volume.rolling(look_len).median()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_LEN).mean()

    out = pd.DataFrame(
        {
            "ret": ret,
            "roll_std": roll_std,
            "vol_rank": vol_rank,
            "vol_median": vol_median,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, look_len, pct_pico, k_caida, k_stop, hold_max):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, look_len, pct_pico, k_caida, k_stop, hold_max)
    ret = ind["ret"]
    roll_std = ind["roll_std"]
    vol_rank = ind["vol_rank"]
    vol_median = ind["vol_median"]
    atr = ind["atr"]

    # (a) barra t-1: pico de volumen + caida fuerte de retorno (liquidacion forzada)
    cond_a = (vol_rank.shift(1) > pct_pico) & (ret.shift(1) < (-k_caida * roll_std.shift(1)))

    # (b) barra t: volumen por debajo de su mediana (actividad vendedora agotada)
    cond_b = volume < vol_median

    # (c) barra t: el cierre no perfora el minimo de t-1 (desplazamiento detenido)
    cond_c = close >= low.shift(1)

    entries = (cond_a & cond_b & cond_c).fillna(False)

    n = len(df)
    idx_arr = np.arange(n)

    # Nivel de salida por reposicion: cierre de la barra t-2 relativa a cada entrada,
    # propagado hasta la siguiente entrada.
    target_exit_level = close.shift(2).where(entries).ffill()

    # Nivel de stop: minimo de t-1 menos k_stop*ATR, fijado en el momento de la entrada
    # y propagado hasta la siguiente entrada.
    stop_level = (low.shift(1) - k_stop * atr).where(entries).ffill()

    # Barras transcurridas desde la ultima entrada (para el stop por tiempo maximo).
    entry_idx = pd.Series(np.where(entries, idx_arr, np.nan), index=df.index).ffill()
    bars_since_entry = idx_arr - entry_idx.to_numpy()

    exit_reposition = close > target_exit_level
    exit_stop = close < stop_level
    exit_hold = pd.Series(bars_since_entry >= hold_max, index=df.index)

    exits = (exit_reposition.fillna(False) | exit_stop.fillna(False) | exit_hold.fillna(False))

    return entries.astype(bool), exits.astype(bool)