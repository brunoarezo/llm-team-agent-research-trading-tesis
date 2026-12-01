import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "g": (0.2, 3.0, "float"),   # multiplicador de amplitud: qué tan grande debe ser el desplazamiento D frente a A
    "N": (5, 30, "int"),        # sesiones (noches) previas usadas para promediar la amplitud de la ventana muerta
    "H": (4, 40, "int"),        # barras máximas en posición (30min c/u) antes de salir por tiempo
    "p": (0.5, 3.0, "float"),   # multiplicador de A para el stop por debajo del precio de entrada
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


def _night_features(df, N):
    """
    Calcula, por 'noche' (sesión de ventana muerta 22:00-00:00), el desplazamiento
    D (en unidades de precio, no de retorno porcentual, para que sea comparable con
    el ATR A), la amplitud media A (promedio de TR de la ventana en las N noches
    ANTERIORES, sin incluir la noche actual) y el nivel de precio previo al inicio
    de la ventana muerta. Todo se mapea de vuelta al índice original de df, pero
    solo se deja visible desde la barra de las 00:00 en adelante (nunca durante las
    propias barras de la ventana, que es cuando esa información todavía no existe).
    """
    idx = df.index
    hour = idx.hour
    minute = idx.minute

    tr = _true_range(df)
    prev_close = df["close"].shift(1)

    # night_id agrupa las barras 22:00-23:30 de un día X con las barras del día X+1
    # (incluida la barra de entrada a las 00:00), desplazando 2h antes de normalizar.
    night_id = (idx + pd.Timedelta(hours=2)).normalize()

    is_window = hour.isin([22, 23])
    is_first_window_bar = is_window & (hour == 22) & (minute == 0)
    is_last_window_bar = is_window & (hour == 23) & (minute == 30)

    base = pd.DataFrame(
        {
            "night_id": night_id,
            "open": df["open"].values,
            "close": df["close"].values,
            "prev_close": prev_close.values,
            "tr": tr.values,
        },
        index=idx,
    )

    first_rows = base.loc[is_first_window_bar]
    last_rows = base.loc[is_last_window_bar]
    window_rows = base.loc[is_window]

    open_by_night = first_rows.groupby("night_id")["open"].first()
    close_by_night = last_rows.groupby("night_id")["close"].last()
    pre_by_night = first_rows.groupby("night_id")["prev_close"].first()
    tr_by_night = window_rows.groupby("night_id")["tr"].mean()

    D_by_night = close_by_night.subtract(open_by_night)  # desplazamiento en precio

    tr_sorted = tr_by_night.sort_index()
    min_p = max(3, N // 2)
    A_by_night = tr_sorted.rolling(window=N, min_periods=min_p).mean().shift(1)

    D_full = base["night_id"].map(D_by_night)
    A_full = base["night_id"].map(A_by_night)
    pre_full = base["night_id"].map(pre_by_night)

    # Ocultar el valor mientras la ventana todavía está en curso: recién es
    # conocible a partir del cierre de la ventana (barra de las 00:00).
    is_window_series = pd.Series(is_window, index=idx)
    D_full = D_full.mask(is_window_series)
    A_full = A_full.mask(is_window_series)
    pre_full = pre_full.mask(is_window_series)

    return tr, D_full, A_full, pre_full


def indicators(df, g, N, H, p):
    tr, D_full, A_full, pre_full = _night_features(df, N)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["D_desplazamiento"] = D_full
    out["A_amplitud_media"] = A_full
    out["umbral_entrada"] = -g * A_full
    out["nivel_pre_ventana"] = pre_full
    return out


def generate_signals(df, g, N, H, p):
    ind = indicators(df, g, N, H, p)

    hour = df.index.hour
    minute = df.index.minute
    is_entry_bar = (hour == 0) & (minute == 0)

    D = ind["D_desplazamiento"]
    A = ind["A_amplitud_media"]

    raw_entry = (
        is_entry_bar
        & D.notna()
        & A.notna()
        & (D < (-g * A))
    )
    entries = raw_entry.fillna(False).astype(bool)

    n = len(df)
    pos = np.arange(n)
    entry_pos_arr = np.where(entries.values, pos, np.nan)
    entry_pos_ffill = pd.Series(entry_pos_arr, index=df.index).ffill()
    bars_since_entry = pd.Series(pos, index=df.index) - entry_pos_ffill

    exit_time = (bars_since_entry >= H).fillna(False)

    entry_price = df["open"].where(entries).ffill()
    A_at_entry = A.where(entries).ffill()
    stop_level = entry_price - p * A_at_entry
    exit_stop = (df["low"] <= stop_level).fillna(False)

    pre_level = ind["nivel_pre_ventana"].ffill()
    exit_recover = (df["close"] > pre_level).fillna(False)

    exits = (exit_time | exit_stop | exit_recover).astype(bool)

    return entries, exits