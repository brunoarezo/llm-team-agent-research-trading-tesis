import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_corte": (0, 23, "int"),
    "atr_n": (5, 30, "int"),
    "drop_atr": (0.2, 3.0, "float"),
    "tic_mult": (0.5, 3.0, "float"),
    "hold_bars": (1, 24, "int"),
}


def indicators(df, hora_corte, atr_n, drop_atr, tic_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # True range con la barra actual y el cierre previo (no usa datos futuros).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR medido SOLO con barras ya cerradas antes de la barra actual:
    # se promedia el TR de las atr_n barras previas y se desplaza 1 barra
    # para excluir por completo la barra en curso.
    atr = tr.rolling(atr_n).mean().shift(1)

    # Retorno en precio de la barra actual (close_t - close_{t-1}).
    bar_return = close - prev_close

    # Ratio de caída respecto al ATR previo -> depende de atr_n y de drop_atr
    # (este último se usa como umbral en generate_signals, aquí se expone
    # el ratio continuo para poder auditar el umbral).
    drop_ratio = bar_return.abs() / atr.replace(0, np.nan)

    # Media de volumen de tics de las 24 barras cerradas ANTERIORES a la
    # actual (excluye la barra en curso mediante shift(1)).
    vol_ma24 = volume.shift(1).rolling(24).mean()
    vol_ratio = volume / vol_ma24.replace(0, np.nan)

    # Hora de cada barra y marca de si coincide con la hora de corte.
    hour = pd.Series(df.index.hour, index=df.index)
    is_cutoff_bar = (hour == hora_corte).astype(int)

    # Umbral de tics expresado como valor continuo (para poder verificar
    # que tic_mult efectivamente mueve el listón exigido).
    tic_threshold_ratio = vol_ratio / tic_mult

    out = pd.DataFrame(
        {
            "hour": hour,
            "is_cutoff_bar": is_cutoff_bar,
            "bar_return": bar_return,
            "atr": atr,
            "drop_ratio": drop_ratio,
            "volume": volume,
            "vol_ma24": vol_ma24,
            "vol_ratio": vol_ratio,
            "tic_threshold_ratio": tic_threshold_ratio,
            "hold_bars": float(hold_bars),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_corte, atr_n, drop_atr, tic_mult, hold_bars):
    ind = indicators(df, hora_corte, atr_n, drop_atr, tic_mult, hold_bars)

    is_cutoff_bar = ind["is_cutoff_bar"].astype(bool)

    # (a) retorno negativo con magnitud > drop_atr * ATR(atr_n), ATR medido
    #     únicamente con barras ya cerradas antes de la entrada.
    drop_condition = (ind["bar_return"] < 0) & (
        ind["bar_return"].abs() > (drop_atr * ind["atr"])
    )

    # (b) volumen de tics > tic_mult * media de volumen de las 24 barras
    #     cerradas previas.
    volume_condition = ind["volume"] > (tic_mult * ind["vol_ma24"])

    raw_signal = is_cutoff_bar & drop_condition & volume_condition
    entries = raw_signal.fillna(False).astype(bool)

    # Salida por tiempo: exactamente hold_bars barras después de cada
    # entrada. shift(hold_bars) traslada cada True hacia adelante en el
    # tiempo usando solo información ya conocida en el pasado (el propio
    # valor de "entries" hold_bars barras atrás), sin mirar al futuro.
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits