import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (3, 15, "int"),
    "k_in": (0.5, 3.0, "float"),
    "mult_v": (1.2, 4.0, "float"),
    "n_ma": (5, 40, "int"),
    "hold_max": (4, 40, "int"),
}

# Ventana fija (no es parámetro libre) para estimar volatilidad y volumen
# "normal" de fondo. 48 barras de 30min = 1 día de sesión continua en cripto.
_N_VOL = 48


def indicators(df, n_caida, k_in, mult_v, n_ma, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Retorno logarítmico de 1 barra (sólo usa cierres pasados y el actual).
    ret1 = np.log(close / close.shift(1))

    # r: retorno acumulado de las últimas n_caida barras, cerrado en la barra actual.
    r = np.log(close / close.shift(n_caida))

    # s: volatilidad "de fondo" de 1 barra, estimada con información ESTRICTAMENTE
    # anterior a la barra actual (shift(1)) para no contaminar el umbral con el
    # propio movimiento que se está evaluando.
    s = ret1.shift(1).rolling(_N_VOL, min_periods=_N_VOL).std()

    # v: volumen de tics de la barra actual (dato ya cerrado, disponible al cierre).
    v = volume

    # v_med: mediana de volumen "de fondo", también con información anterior a la
    # barra actual, para que un pico de volumen no infle su propio umbral de
    # comparación.
    v_med = volume.shift(1).rolling(_N_VOL, min_periods=_N_VOL).median()

    ma = close.rolling(n_ma, min_periods=n_ma).mean()

    out = pd.DataFrame(
        {
            "r": r,
            "s": s,
            "v": v,
            "v_med": v_med,
            "ma": ma,
            "umbral_r": -k_in * s * np.sqrt(n_caida),
            "umbral_v": mult_v * v_med,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_caida, k_in, mult_v, n_ma, hold_max):
    close = df["close"]
    ind = indicators(df, n_caida, k_in, mult_v, n_ma, hold_max)

    cond_caida = ind["r"] < ind["umbral_r"]
    cond_volumen = ind["v"] > ind["umbral_v"]

    raw_entry = (cond_caida & cond_volumen).fillna(False)
    above_ma = (close > ind["ma"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    raw_entry_vals = raw_entry.to_numpy()
    above_ma_vals = above_ma.to_numpy()
    ma_valid = ind["ma"].notna().to_numpy()

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_by_ma = ma_valid[i] and above_ma_vals[i]
            exit_by_time = bars_held >= hold_max
            if exit_by_ma or exit_by_time:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits