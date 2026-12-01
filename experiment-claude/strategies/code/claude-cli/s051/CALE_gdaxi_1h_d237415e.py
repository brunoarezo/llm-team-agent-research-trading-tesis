import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (15, 19, "int"),
    "n_barras": (1, 6, "int"),
    "stop_atr": (1.0, 6.0, "float"),
    "atr_periodo": (7, 28, "int"),
}


def indicators(df, hora_cierre, n_barras, stop_atr, atr_periodo):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1.0 / atr_periodo, adjust=False, min_periods=atr_periodo).mean()

    hora = pd.Series(df.index.hour, index=df.index)
    es_cierre_sesion = hora == hora_cierre

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["hora"] = hora
    out["es_cierre_sesion"] = es_cierre_sesion.astype(int)
    return out


def generate_signals(df, hora_cierre, n_barras, stop_atr, atr_periodo):
    close = df["close"]
    n = len(df)

    ind = indicators(df, hora_cierre, n_barras, stop_atr, atr_periodo)
    atr = ind["atr"]
    hora = ind["hora"]

    entries = (hora == hora_cierre)
    # No se puede evaluar ATR fiable hasta que haya suficientes barras
    entries = entries & atr.notna()

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    entry_price = np.nan
    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            stop_activado = False
            if not np.isnan(atr_arr[i]) and not np.isnan(entry_price):
                nivel_stop = entry_price - stop_atr * atr_arr[i]
                if close_arr[i] < nivel_stop:
                    stop_activado = True

            if barras_en_posicion >= n_barras or stop_activado:
                exits_arr[i] = True
                en_posicion = False
                entry_price = np.nan
                barras_en_posicion = 0
            # si la misma barra también cumpliera condición de entrada,
            # no reabrimos hasta la barra siguiente (evita solapes)
            continue

        if entries_arr[i]:
            en_posicion = True
            entry_price = close_arr[i]
            barras_en_posicion = 0

    entries_final = pd.Series(entries_arr, index=df.index) & ~pd.Series(exits_arr, index=df.index)
    exits_final = pd.Series(exits_arr, index=df.index)

    return entries_final, exits_final