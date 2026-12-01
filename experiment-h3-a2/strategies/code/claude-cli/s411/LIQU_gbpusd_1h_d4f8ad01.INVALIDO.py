import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (3, 8, "int"),
    "caida_pct": (0.002, 0.015, "float"),
    "mult_tics": (0.5, 2.0, "float"),
    "hold_max": (3, 25, "int"),
}


def indicators(df, n_caida, caida_pct, mult_tics, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Retorno acumulado de las ultimas n_caida barras (causal: compara con el cierre de n_caida barras atras)
    ret_n = close / close.shift(n_caida) - 1.0

    # Cuenta de barras consecutivas con cierre descendente dentro de la ventana de n_caida barras
    diff_neg = (close.diff() < 0).astype(float)
    streak_count = diff_neg.rolling(n_caida).sum()

    # Actividad: volumen (proxy de tics) medio de las ultimas n_caida barras
    avg_vol_n = volume.rolling(n_caida).mean()
    # Mediana de volumen de las ultimas 100 barras (causal, incluye la barra actual, no el futuro)
    median_vol_100 = volume.rolling(100, min_periods=20).median()

    # Media movil usada para la salida
    ma_exit = close.rolling(n_caida + 2).mean()

    out = pd.DataFrame(
        {
            "ret_n": ret_n,
            "streak_count": streak_count,
            "avg_vol_n": avg_vol_n,
            "median_vol_100": median_vol_100,
            "ma_exit": ma_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_caida, caida_pct, mult_tics, hold_max):
    close = df["close"]
    ind = indicators(df, n_caida, caida_pct, mult_tics, hold_max)

    streak_ok = ind["streak_count"] >= n_caida
    caida_ok = ind["ret_n"] <= -caida_pct
    # La caida NO debe venir con expansion de actividad: volumen medio por debajo del umbral
    actividad_ok = ind["avg_vol_n"] <= (mult_tics * ind["median_vol_100"])

    raw_entries = (streak_ok & caida_ok & actividad_ok).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    ma_exit_vals = ind["ma_exit"].to_numpy()
    close_vals = close.to_numpy()
    raw_entries_vals = raw_entries.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            ma_ok = not np.isnan(ma_exit_vals[i]) and close_vals[i] > ma_exit_vals[i]
            time_ok = bars_in_trade >= hold_max
            if ma_ok or time_ok:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if raw_entries_vals[i]:
            entries[i] = True
            in_position = True
            bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits