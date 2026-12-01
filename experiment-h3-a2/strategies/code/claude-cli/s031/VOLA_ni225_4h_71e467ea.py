import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_exp": (1.0, 3.0, "float"),
    "k_cierre": (0.1, 0.5, "float"),
    "hold_bars": (3, 20, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, atr_n, k_exp, k_cierre, hold_bars, stop_atr):
    """
    Valores continuos intermedios, calculados solo con la barra actual y
    anteriores (sin lookahead):
      - tr: rango verdadero de la barra.
      - atr: media móvil del tr sobre atr_n barras.
      - expansion: tr / atr (expansión de rango relativa).
      - cierre_relativo: posición del cierre dentro del rango high-low.
      - bajista: 1.0 si la barra cerró por debajo del cierre anterior, 0.0 si no.
    """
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

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    expansion = tr / atr

    rango = (high - low).replace(0.0, np.nan)
    cierre_relativo = (close - low) / rango

    bajista = (close < prev_close).astype(float)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "expansion": expansion,
            "cierre_relativo": cierre_relativo,
            "bajista": bajista,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k_exp, k_cierre, hold_bars, stop_atr):
    """
    Entrada larga: barra de 4h cerrada con expansión de rango anormal
    (expansion > k_exp), cierre en la parte baja de su propio rango
    (cierre_relativo < k_cierre) y bajista frente al cierre previo.
    La señal se evalúa sobre la barra ya cerrada i-1 y la entrada se
    marca en la barra siguiente i (apertura).

    Salida: la primera de estas tres condiciones tras la entrada:
      - close supera el máximo de la barra de señal (objetivo alcanzado),
      - han transcurrido hold_bars barras desde la entrada,
      - close cae por debajo de (low de la barra de señal - stop_atr * atr
        de la barra de señal) (stop de protección).
    """
    ind = indicators(df, atr_n, k_exp, k_cierre, hold_bars, stop_atr)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    signal = (
        (ind["expansion"] > k_exp)
        & (ind["cierre_relativo"] < k_cierre)
        & (ind["bajista"] > 0.5)
    ).fillna(False)

    n = len(df)
    close_arr = close.values
    high_arr = high.values
    low_arr = low.values
    atr_arr = ind["atr"].values
    signal_arr = signal.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_target = np.nan
    entry_stop = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = False

            if close_arr[i] > entry_target:
                exit_now = True
            elif bars_in_trade >= hold_bars:
                exit_now = True
            elif close_arr[i] < entry_stop:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_target = np.nan
                entry_stop = np.nan
        else:
            if i > 0 and signal_arr[i - 1]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                entry_target = high_arr[i - 1]
                sig_atr = atr_arr[i - 1]
                if np.isnan(sig_atr):
                    entry_stop = -np.inf
                else:
                    entry_stop = low_arr[i - 1] - stop_atr * sig_atr

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s