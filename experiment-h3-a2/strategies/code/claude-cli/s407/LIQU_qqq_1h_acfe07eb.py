import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barra_entrada": (1, 3, "int"),
    "umbral_gap": (0.001, 0.02, "float"),
    "mult_rango": (0.5, 3.0, "float"),
    "ventana_rango": (10, 80, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, barra_entrada, umbral_gap, mult_rango, ventana_rango, hold_bars):
    out = pd.DataFrame(index=df.index)

    date_key = df.index.normalize()

    # Posición de la barra dentro de la sesión (0 = primera barra). cumcount()
    # solo cuenta cuántas barras del mismo día ya quedaron atrás: es una
    # propiedad estructural de la posición de la fila, no requiere conocer
    # cuántas barras quedan por venir en el día.
    session_bar_count = df.groupby(date_key).cumcount()
    out["session_bar_count"] = session_bar_count

    # Valores de la primera barra de cada sesión. transform("first") propaga
    # el valor de la fila más temprana del grupo: para esa primera fila es su
    # propio dato (contemporáneo), y para las filas posteriores es un dato de
    # una barra que ya cerró antes.
    first_open = df.groupby(date_key)["open"].transform("first")
    first_close = df.groupby(date_key)["close"].transform("first")
    first_high = df.groupby(date_key)["high"].transform("first")
    first_low = df.groupby(date_key)["low"].transform("first")

    out["first_open"] = first_open
    out["first_close"] = first_close
    out["first_high"] = first_high
    out["first_low"] = first_low

    range_rel_first = (first_high - first_low) / first_close
    out["range_rel_first"] = range_rel_first

    # Rango relativo barra a barra y su media móvil desplazada una barra hacia
    # adelante (shift(1), nunca shift negativo): en la barra t solo se usa
    # información de barras estrictamente anteriores a t.
    bar_range_rel = (df["high"] - df["low"]) / df["close"]
    avg_range_rel = (
        bar_range_rel.rolling(ventana_rango, min_periods=ventana_rango)
        .mean()
        .shift(1)
    )
    out["avg_range_rel"] = avg_range_rel

    # Cierre de la última barra del día anterior. daily_last_close agrega por
    # día (sin mezclar datos entre días distintos) y shift(1) sobre la serie
    # diaria apunta siempre al día calendario previo, que ya terminó por
    # completo antes de que empiece el día actual.
    daily_last_close = df.groupby(date_key)["close"].last()
    prev_day_close = daily_last_close.shift(1)
    prev_close_mapped = pd.Series(date_key, index=df.index).map(prev_day_close)
    out["prev_close"] = prev_close_mapped

    gap = first_open / out["prev_close"] - 1
    out["gap"] = gap

    return out


def generate_signals(df, barra_entrada, umbral_gap, mult_rango, ventana_rango, hold_bars):
    ind = indicators(df, barra_entrada, umbral_gap, mult_rango, ventana_rango, hold_bars)
    date_key = df.index.normalize()

    cond_gap = ind["gap"] < -umbral_gap
    cond_first_bear = ind["first_close"] < ind["first_open"]
    cond_range = ind["range_rel_first"] > (mult_rango * ind["avg_range_rel"])
    cond_bar_position = ind["session_bar_count"] == barra_entrada

    entry_cond = (
        cond_gap
        & cond_first_bear
        & cond_range
        & cond_bar_position
        & ind["avg_range_rel"].notna()
        & ind["prev_close"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].to_numpy()
    first_high_vals = ind["first_high"].to_numpy()
    entry_vals = entry_cond.to_numpy()

    positions_series = pd.Series(np.arange(len(df)), index=df.index)

    # Se recorre día por día. Dentro de cada día, la salida de una posición
    # solo se decide mirando barras que van del cierre de la barra de entrada
    # en adelante (nunca antes), siguiendo el orden temporal real: esto es
    # simular la operación hacia adelante, no usar información futura en la
    # barra de entrada.
    for _, idxs in positions_series.groupby(date_key):
        positions = idxs.to_numpy()
        n = len(positions)
        for local_i in range(n):
            global_i = positions[local_i]
            if not entry_vals[global_i]:
                continue

            entries.iloc[global_i] = True

            target_local = min(local_i + hold_bars, n - 1)
            exit_local = target_local
            target_high = first_high_vals[global_i]

            for j in range(local_i + 1, target_local + 1):
                if close_vals[positions[j]] > target_high:
                    exit_local = j
                    break

            exit_global = positions[exit_local]
            exits.iloc[exit_global] = True

    return entries, exits