import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_debilidad": (2, 12, "int"),
    "hora_corte": (12, 20, "int"),
    "hora_salida": (0, 12, "int"),
    "tp_pct": (0.01, 0.10, "float"),
    "sl_pct": (0.01, 0.10, "float"),
}


def indicators(df, n_barras_debilidad, hora_corte, hora_salida, tp_pct, sl_pct):
    close = df["close"]
    idx = df.index

    ret_debilidad = close / close.shift(n_barras_debilidad) - 1.0

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    es_viernes_corte = (dow == 4) & (hour == hora_corte)
    es_domingo_salida = (dow == 6) & (hour >= hora_salida)
    es_lunes = (dow == 0)

    out = pd.DataFrame(index=idx)
    out["ret_debilidad"] = ret_debilidad
    out["es_viernes_corte"] = es_viernes_corte.astype(int)
    out["es_domingo_salida"] = es_domingo_salida.astype(int)
    out["es_lunes"] = es_lunes.astype(int)
    return out


def generate_signals(df, n_barras_debilidad, hora_corte, hora_salida, tp_pct, sl_pct):
    close = df["close"]
    idx = df.index
    n = len(df)

    ret_debilidad = close / close.shift(n_barras_debilidad) - 1.0

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    es_viernes_corte = (dow == 4) & (hour == hora_corte)
    es_domingo_salida = (dow == 6) & (hour >= hora_salida)
    es_lunes = (dow == 0)

    entries = (es_viernes_corte & (ret_debilidad < 0)).fillna(False)

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    es_domingo_salida_arr = es_domingo_salida.to_numpy()
    es_lunes_arr = es_lunes.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entered_lunes_pending = False

    for i in range(n):
        if in_position:
            ret_acum = close_arr[i] / entry_price - 1.0
            hit_tp = ret_acum >= tp_pct
            hit_sl = ret_acum <= -sl_pct
            hit_domingo = es_domingo_salida_arr[i]
            hit_lunes_forzoso = es_lunes_arr[i]

            if hit_tp or hit_sl or hit_domingo or hit_lunes_forzoso:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]

    exits = pd.Series(exits_arr, index=idx)

    return entries, exits