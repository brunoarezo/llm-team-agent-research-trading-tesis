import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_canal": (5, 25, "int"),
    "max_runup": (0.1, 1.0, "float"),
    "hold_bars": (1, 6, "int"),
}

# Horas del broker consideradas en la logica de la estrategia (timeframe 2h, 12 barras/dia).
_SIGNAL_HOURS = [4, 6, 8, 10, 12, 14, 16, 18, 20]
_EXCLUDED_HOUR = 0  # cubre el corte de mantenimiento (NY 17:00-19:00): no operable, no cuenta.


def _operable_mask(df):
    return df.index.hour != _EXCLUDED_HOUR


def indicators(df, n_canal, max_runup, hold_bars):
    # hold_bars no interviene en el calculo de los valores continuos (solo afecta la salida),
    # pero se declara para cumplir el contrato de parametros explicitos.
    op_mask = _operable_mask(df)

    df_op = df.loc[op_mask]

    # nivel_t = maximo de los CLOSE de las n_canal barras operables anteriores a t (sin incluir t).
    nivel_op = df_op["close"].rolling(n_canal).max().shift(1)
    # rango_medio_t = media de (high-low) de esas mismas n_canal barras operables.
    rango_op = (df_op["high"] - df_op["low"]).rolling(n_canal).mean().shift(1)
    # close de la barra operable inmediatamente anterior (para el discriminante de primer quiebre).
    prev_close_op = df_op["close"].shift(1)

    nivel_full = nivel_op.reindex(df.index)
    rango_medio_full = rango_op.reindex(df.index)
    prev_close_full = prev_close_op.reindex(df.index)

    out = pd.DataFrame(index=df.index)
    out["nivel"] = nivel_full
    out["rango_medio"] = rango_medio_full
    out["prev_close_operable"] = prev_close_full
    # distancia desde la apertura hasta el nivel, expresada en rangos medios (valor continuo de diagnostico).
    out["open_to_nivel_ratio"] = (nivel_full - df["open"]) / rango_medio_full
    return out


def generate_signals(df, n_canal, max_runup, hold_bars):
    ind = indicators(df, n_canal, max_runup, hold_bars)
    nivel_full = ind["nivel"]
    rango_full = ind["rango_medio"]
    prev_close_full = ind["prev_close_operable"]

    hour = df.index.hour
    op_mask = pd.Series(_operable_mask(df), index=df.index)
    signal_mask = pd.Series(hour, index=df.index).isin(_SIGNAL_HOURS)

    valid = nivel_full.notna() & rango_full.notna() & prev_close_full.notna() & (rango_full > 0)

    cond1 = df["close"] > nivel_full          # quiebre al cierre
    cond2 = prev_close_full <= nivel_full      # primer quiebre (barra anterior aun no habia roto)
    cond3 = df["open"] <= nivel_full           # no abrio ya por encima del nivel
    cond4 = (nivel_full - df["open"]) <= (max_runup * rango_full)  # abrio pegada al techo

    entries_raw = signal_mask & op_mask & valid & cond1 & cond2 & cond3 & cond4

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    op_positions = np.flatnonzero(op_mask.values)
    pos_to_rank = -np.ones(n, dtype=int)
    pos_to_rank[op_positions] = np.arange(len(op_positions))

    close_vals = df["close"].values
    nivel_vals = nivel_full.values
    entry_positions = np.flatnonzero(entries_raw.values)

    in_position_until = -1  # posicion (indice entero) de la ultima barra con posicion abierta

    for pos in entry_positions:
        if pos <= in_position_until:
            # ya hay una posicion abierta (requisito 5): no se toma esta senal
            continue

        rank = pos_to_rank[pos]
        if rank < 0:
            continue

        target_rank = rank + hold_bars
        if target_rank >= len(op_positions):
            # no hay suficientes barras operables futuras para definir una salida valida
            continue

        nivel_frozen = nivel_vals[pos]

        chosen_exit = op_positions[target_rank]
        for r in range(rank + 1, target_rank + 1):
            p = op_positions[r]
            if close_vals[p] < nivel_frozen:
                chosen_exit = p
                break

        entries.iloc[pos] = True
        exits.iloc[chosen_exit] = True
        in_position_until = chosen_exit

    return entries, exits