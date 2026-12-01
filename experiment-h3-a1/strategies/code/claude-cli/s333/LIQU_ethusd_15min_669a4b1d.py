import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (10, 40, "int"),
    "umbral_caida": (1.2, 3.5, "float"),
    "decil_rango": (0.10, 0.45, "float"),
    "objetivo_atr": (0.5, 2.0, "float"),
    "hold_max": (4, 16, "int"),
}


def _atr(df, periodo):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(periodo, min_periods=periodo).mean()
    return atr


def indicators(df, atr_periodo, umbral_caida, decil_rango, objetivo_atr, hold_max):
    atr = _atr(df, atr_periodo)
    ret_3b = df["close"] - df["close"].shift(3)
    caida_normalizada = ret_3b / atr.replace(0, np.nan)

    rango = df["high"] - df["low"]
    posicion_en_rango = (df["close"] - df["low"]) / rango.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["caida_normalizada"] = caida_normalizada
    out["posicion_en_rango"] = posicion_en_rango
    return out


def generate_signals(df, atr_periodo, umbral_caida, decil_rango, objetivo_atr, hold_max):
    ind = indicators(df, atr_periodo, umbral_caida, decil_rango, objetivo_atr, hold_max)
    atr = ind["atr"]
    caida_normalizada = ind["caida_normalizada"]
    posicion_en_rango = ind["posicion_en_rango"]

    condicion_caida = caida_normalizada < -umbral_caida
    condicion_rango = posicion_en_rango < decil_rango

    entries = (condicion_caida & condicion_rango).fillna(False)
    entries = entries.to_numpy(copy=True)

    close = df["close"].to_numpy(copy=True)
    atr_vals = atr.to_numpy(copy=True)

    n = len(df)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    barras_en_pos = 0

    for i in range(n):
        if in_position:
            barras_en_pos += 1
            objetivo_alcanzado = False
            if not np.isnan(entry_atr) and entry_atr > 0:
                if close[i] - entry_price >= objetivo_atr * entry_atr:
                    objetivo_alcanzado = True
            if objetivo_alcanzado or barras_en_pos >= hold_max:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                barras_en_pos = 0
                continue

        if not in_position and entries[i]:
            in_position = True
            entry_price = close[i]
            entry_atr = atr_vals[i]
            barras_en_pos = 0
        else:
            entries[i] = False if not in_position and not entries[i] else entries[i]

    entries_out = pd.Series(entries, index=df.index)
    exits_out = pd.Series(exits, index=df.index)

    return entries_out, exits_out