import numpy as np
import pandas as pd

PARAM_SPACE = {
    "buf": (0.15, 1.2, "float"),
    "na": (16, 128, "int"),
    "hold": (6, 96, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _nivel_causal(df):
    """
    Nivel(d) = maximo de los high de las barras de broker 00,02,04,06,08
    del mismo dia de broker d.

    Calculado de forma estrictamente causal:
      - dentro de la ventana iliquida (horas 0-8) se expone un cummax
        PARCIAL (solo usa barras ya cerradas de esa misma ventana, nunca
        barras futuras del mismo dia).
      - fuera de la ventana (horas 10,12,...,22) se propaga hacia
        adelante (ffill) el ultimo valor de cummax disponible, que ya
        quedo fijo al cerrar la barra de las 08:00 -- es decir, solo usa
        informacion ya cerrada antes de la barra candidata.
      - el ffill esta acotado a cada dia de broker (groupby), asi que no
        se contamina con el dia anterior.
    """
    hour = df.index.hour
    day_id = df.index.normalize()

    mask_iliquid = np.isin(hour, [0, 2, 4, 6, 8])
    high_iliquid = df["high"].where(mask_iliquid)

    # cummax causal dentro de cada dia, solo sobre las barras iliquidas
    partial_max = high_iliquid.groupby(day_id).cummax()

    # propaga hacia adelante DENTRO del mismo dia (no cruza a otro dia)
    nivel = partial_max.groupby(day_id).ffill()
    return nivel


def indicators(df, buf, na, hold):
    hour = df.index.hour
    mask_candidate = np.isin(hour, [12, 14, 16, 18])

    nivel = _nivel_causal(df)

    tr = _true_range(df)
    # ATR sobre las 'na' barras ANTERIORES a la barra actual (dato
    # cerrado): se calcula el rolling mean hasta la barra previa y se
    # desplaza una posicion, de modo que en la barra t solo se usa
    # informacion de las barras t-na .. t-1.
    atr_raw = tr.rolling(window=na, min_periods=na).mean()
    atr = atr_raw.shift(1)

    nivel_buf = nivel + buf * atr
    dist_to_breakout = df["close"] - nivel_buf

    out = pd.DataFrame(
        {
            "nivel": nivel,
            "atr": atr,
            "nivel_buf": nivel_buf,
            "dist_to_breakout": dist_to_breakout,
            "is_candidate": mask_candidate.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, buf, na, hold):
    ind = indicators(df, buf, na, hold)

    hour = df.index.hour
    mask_candidate = np.isin(hour, [12, 14, 16, 18])

    close = df["close"].to_numpy()
    nivel_arr = ind["nivel"].to_numpy()
    nivel_buf_arr = ind["nivel_buf"].to_numpy()
    hour_arr = hour.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_exit = False
    entry_idx = -1
    entry_level = np.nan
    hold_int = int(round(hold))

    for i in range(n):
        if in_position:
            if pending_exit:
                # la barra que debia liquidar caia en la medianoche
                # (hora de broker 00:00): se liquida al cierre de la
                # siguiente barra operable, sin reevaluar la condicion.
                if hour_arr[i] != 0:
                    exits[i] = True
                    in_position = False
                    pending_exit = False
                    entry_idx = -1
                    entry_level = np.nan
                continue

            bars_since = i - entry_idx
            clock_due = bars_since >= hold_int
            c = close[i]
            invalid_due = (not np.isnan(entry_level)) and (c < entry_level)

            if clock_due or invalid_due:
                if hour_arr[i] == 0:
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                    entry_level = np.nan
        else:
            if mask_candidate[i]:
                nb = nivel_buf_arr[i]
                c = close[i]
                if not np.isnan(nb) and c > nb:
                    entries[i] = True
                    in_position = True
                    entry_idx = i
                    entry_level = nivel_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits