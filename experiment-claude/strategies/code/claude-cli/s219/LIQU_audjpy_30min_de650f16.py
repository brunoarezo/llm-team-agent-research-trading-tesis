import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_actividad": (10, 60, "int"),      # ventana (en barras) para volumen mediano y volatilidad de referencia
    "frac_liquidez": (0.2, 0.9, "float"),  # umbral de volumen de tics respecto a la mediana de referencia
    "k_desplaz": (0.5, 3.0, "float"),      # múltiplo de la desviación típica de referencia exigido a la caída
    "hold_max": (2, 20, "int"),            # barras máximas en posición antes de forzar la salida
}


def indicators(df, n_actividad, frac_liquidez, k_desplaz, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Retorno de cierre a cierre de la barra recién cerrada.
    returns = close.pct_change()

    # Estadísticos de referencia calculados EXCLUSIVAMENTE con barras previas
    # (shift(1) antes del rolling) para que la condición de "volumen bajo" y
    # la condición de "caída desproporcionada" no se midan contra sí mismas:
    # si el propio valor formara parte de su referencia, ambas condiciones
    # podrían volverse mutuamente excluyentes y la señal nunca dispararía.
    ref_volume_median = volume.shift(1).rolling(n_actividad).median()
    ref_return_std = returns.shift(1).rolling(n_actividad).std()

    volume_ratio = volume / ref_volume_median
    return_z = returns / ref_return_std

    out = pd.DataFrame(
        {
            "returns": returns,
            "ref_volume_median": ref_volume_median,
            "ref_return_std": ref_return_std,
            "volume_ratio": volume_ratio,
            "return_z": return_z,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_actividad, frac_liquidez, k_desplaz, hold_max):
    ind = indicators(df, n_actividad, frac_liquidez, k_desplaz, hold_max)

    low_liquidity = df["volume"] < (frac_liquidez * ind["ref_volume_median"])
    big_drop = ind["returns"] < (-k_desplaz * ind["ref_return_std"])
    raw_entries = (low_liquidity & big_drop).fillna(False).to_numpy()

    close = df["close"].to_numpy(dtype=float)
    prev_close = df["close"].shift(1).to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    target_price = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            recovered = close[i] >= target_price
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits[i] = True
                in_position = False
        else:
            if raw_entries[i] and not np.isnan(prev_close[i]):
                entries[i] = True
                in_position = True
                target_price = prev_close[i]  # cierre de la barra anterior a la entrada
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits