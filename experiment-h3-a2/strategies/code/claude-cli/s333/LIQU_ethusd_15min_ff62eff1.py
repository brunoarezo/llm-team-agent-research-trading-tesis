import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "vol_len": (5, 40, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "factor_vol": (1.0, 4.0, "float"),
    "k_obj": (0.3, 2.0, "float"),
}

# Parámetros fijos internos de la tesis (no libres, no escalan posición,
# forman parte de la definición de la señal):
_CAIDA_LEN = 2      # barras atrás para medir el desplome (mecha vs cierre previo)
_POS_CIERRE = 0.5   # el cierre debe quedar en la mitad superior del rango
_HOLD_MAX = 8        # barras máximas en posición


def indicators(df, atr_len, vol_len, k_atr, factor_vol, k_obj):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # media de volumen de tics de las vol_len barras ANTERIORES (excluye la barra actual)
    vol_avg = volume.shift(1).rolling(vol_len, min_periods=vol_len).mean()

    drop_ref = close.shift(_CAIDA_LEN)
    drop_atr = (drop_ref - low) / atr

    vol_ratio = volume / vol_avg

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    out = pd.DataFrame(
        {
            "atr": atr,
            "vol_avg": vol_avg,
            "drop_atr": drop_atr,
            "vol_ratio": vol_ratio,
            "close_pos": close_pos,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_len, vol_len, k_atr, factor_vol, k_obj):
    ind = indicators(df, atr_len, vol_len, k_atr, factor_vol, k_obj)

    cond_a = ind["drop_atr"] > k_atr           # mínimo muy por debajo del cierre de hace caida_len barras
    cond_b = ind["vol_ratio"] > factor_vol      # actividad (tics) muy por encima de su media
    cond_c = ind["close_pos"] > _POS_CIERRE     # cierre ya recuperó la mitad superior del rango

    raw_entry = (cond_a & cond_b & cond_c).fillna(False)

    n = len(df)
    close_arr = df["close"].values
    atr_arr = ind["atr"].values
    raw_entry_arr = raw_entry.values

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_price = None
    entry_atr = None
    bars_held = 0

    for i in range(n):
        if in_pos:
            bars_held += 1
            target_valid = entry_price is not None and entry_atr is not None and not math.isnan(entry_atr)
            hit_target = target_valid and close_arr[i] > (entry_price + k_obj * entry_atr)
            if hit_target or bars_held >= _HOLD_MAX:
                exits.iat[i] = True
                in_pos = False
                entry_price = None
                entry_atr = None
                bars_held = 0
        else:
            if raw_entry_arr[i] and not math.isnan(atr_arr[i]):
                entries.iat[i] = True
                in_pos = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                bars_held = 0

    return entries, exits