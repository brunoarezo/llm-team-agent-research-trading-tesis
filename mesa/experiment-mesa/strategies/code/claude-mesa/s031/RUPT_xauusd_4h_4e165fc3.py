import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (4, 14, "int"),
    "z": (0.30, 0.90, "float"),
    "h": (3, 15, "int"),
    "tgt": (0.5, 4.5, "float"),
}


def indicators(df, w, z, h, tgt):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Bloque C: las w barras YA CERRADAS más recientes respecto de la barra
    # actual (excluye la barra en curso -> shift(1) sobre un rolling que
    # termina en la barra anterior). Esto evita el autorreferenciamiento
    # que impedía cualquier ruptura (el techo no puede incluir la propia
    # barra que intenta romperlo).
    c_high_max = high.rolling(w).max().shift(1)
    c_low_min = low.rolling(w).min().shift(1)
    RC = c_high_max - c_low_min
    TC = c_high_max

    # Bloque P: las w barras disjuntas inmediatamente anteriores a C.
    p_high_max = high.rolling(w).max().shift(1 + w)
    p_low_min = low.rolling(w).min().shift(1 + w)
    RP = p_high_max - p_low_min

    compress_ratio = RC / RP.replace(0.0, np.nan)
    cushion = 0.15 * RP
    entry_level = TC + cushion
    target_level_unit = close + tgt * RC  # referencia continua (no usa futuro)

    out = pd.DataFrame(
        {
            "RC": RC,
            "RP": RP,
            "TC": TC,
            "compress_ratio": compress_ratio,
            "cushion": cushion,
            "entry_level": entry_level,
            "target_level_unit": target_level_unit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w, z, h, tgt):
    ind = indicators(df, w, z, h, tgt)

    close = df["close"].to_numpy()
    RC = ind["RC"].to_numpy()
    RP = ind["RP"].to_numpy()
    entry_level = ind["entry_level"].to_numpy()

    n = len(df)
    try:
        hour = df.index.hour.to_numpy()
    except AttributeError:
        hour = np.full(n, -1)  # si el índice no trae hora, nunca es "00:00"

    valid = np.isfinite(RC) & np.isfinite(RP) & (RP > 0)
    compressed = valid & (RC <= z * RP)
    broke_out = valid & (close > entry_level)
    cond_entry = compressed & broke_out & (hour != 0)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position_open = False
    entry_price = 0.0
    entry_rc = 0.0
    entry_idx = -1
    pending_exit = False

    for i in range(n):
        if position_open:
            if pending_exit:
                exits[i] = True
                position_open = False
                pending_exit = False
                continue

            bars_held = i - entry_idx
            target_hit = np.isfinite(entry_rc) and close[i] >= entry_price + tgt * entry_rc
            time_hit = bars_held >= h

            if target_hit or time_hit:
                if hour[i] == 0:
                    pending_exit = True
                else:
                    exits[i] = True
                    position_open = False
        else:
            if cond_entry[i]:
                entries[i] = True
                position_open = True
                entry_price = close[i]
                entry_rc = RC[i]
                entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits