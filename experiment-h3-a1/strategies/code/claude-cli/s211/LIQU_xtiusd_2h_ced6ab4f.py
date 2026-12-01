import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 120, "int"),
    "pct_vol": (0.80, 0.98, "float"),
    "frac_cierre": (0.1, 0.5, "float"),
    "ma_largo": (50, 250, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, ventana, pct_vol, frac_cierre, ma_largo, hold_bars):
    # Umbral de actividad de tics: cuantil `pct_vol` del volumen (proxy de
    # actividad de tics) sobre una ventana móvil que termina en la barra
    # actual (sin mirar al futuro).
    vol_threshold = df["volume"].rolling(ventana, min_periods=ventana).quantile(pct_vol)

    # Posición del cierre dentro del rango propio de la barra: 0 = cierre en
    # el mínimo (liquidación total hacia abajo), 1 = cierre en el máximo.
    bar_range = (df["high"] - df["low"]).replace(0.0, np.nan)
    close_range_frac = (df["close"] - df["low"]) / bar_range

    # Media móvil larga como filtro de estructura alcista intacta.
    ma_largo_serie = df["close"].rolling(ma_largo, min_periods=ma_largo).mean()

    out = pd.DataFrame(
        {
            "volume": df["volume"],
            "vol_threshold": vol_threshold,
            "close_range_frac": close_range_frac,
            "ma_largo": ma_largo_serie,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana, pct_vol, frac_cierre, ma_largo, hold_bars):
    ind = indicators(
        df,
        ventana=ventana,
        pct_vol=pct_vol,
        frac_cierre=frac_cierre,
        ma_largo=ma_largo,
        hold_bars=hold_bars,
    )

    bearish = df["close"] < df["open"]
    vol_extreme = df["volume"] > ind["vol_threshold"]
    liquidacion_al_cierre = ind["close_range_frac"] <= frac_cierre
    estructura_alcista = df["close"] > ind["ma_largo"]

    # NaN en cualquier condición produce False de forma natural (no hay
    # comparaciones válidas durante el calentamiento de las ventanas).
    raw_entry = bearish & vol_extreme & liquidacion_al_cierre & estructura_alcista

    opens = df["open"].to_numpy()
    closes = df["close"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_open = None
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            # Salida por absorción del inventario (cierre supera la apertura
            # de la barra de entrada) o por límite de tiempo, lo que ocurra
            # primero. Ambas condiciones se evalúan solo con datos hasta la
            # barra actual.
            if closes[i] > entry_open or bars_since_entry >= hold_bars:
                exits_arr[i] = True
                in_position = False
                entry_open = None
                bars_since_entry = 0
        else:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_open = opens[i]
                bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits