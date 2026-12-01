import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k_dose": (0.2, 2.5, "float"),
    "w_sigma": (20, 150, "int"),
    "n_ov": (1, 3, "int"),
    "target_mult": (0.1, 1.5, "float"),
}


def indicators(df, k_dose, w_sigma, n_ov, target_mult):
    hour = df.index.hour
    operable = hour != 0

    close = df["close"]
    open_ = df["open"]

    # Subserie de barras operables (excluye hora 0), preservando el indice original.
    sub_close = close[operable]
    sub_open = open_[operable]

    # Retornos logaritmicos encadenados SOLO entre barras operables consecutivas.
    sub_logret = np.log(sub_close / sub_close.shift(1))
    sub_sigma = sub_logret.rolling(window=w_sigma, min_periods=w_sigma).std()

    # P0: open de la primera barra operable de la ventana nocturna (n_ov barras atras,
    # contando dentro de la secuencia de barras operables).
    sub_P0 = sub_open.shift(n_ov - 1)

    # Dosis z, definida unicamente sobre barras operables.
    sub_z = (sub_close / sub_P0 - 1.0) / (sub_sigma * np.sqrt(n_ov))

    sigma_bar = sub_sigma.reindex(df.index)
    P0 = sub_P0.reindex(df.index)
    z = sub_z.reindex(df.index)

    target_price = close * (1.0 + target_mult * sigma_bar)

    out = pd.DataFrame(
        {
            "hour": hour,
            "sigma_bar": sigma_bar,
            "P0": P0,
            "z": z,
            "target_price": target_price,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_dose, w_sigma, n_ov, target_mult):
    ind = indicators(df, k_dose, w_sigma, n_ov, target_mult)

    hour = ind["hour"].values
    z = ind["z"].values
    sigma_bar = ind["sigma_bar"].values
    high = df["high"].values
    close = df["close"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    entry_price = np.nan
    entry_sigma = np.nan

    for i in range(n):
        if not in_position:
            if (
                hour[i] == 12
                and not np.isnan(z[i])
                and not np.isnan(sigma_bar[i])
                and z[i] <= -k_dose
            ):
                entries[i] = True
                in_position = True
                entry_i = i
                entry_price = close[i]
                entry_sigma = sigma_bar[i]
        else:
            bars_since = i - entry_i
            if bars_since == 1:
                # Barra de hora 16 (= NY 09:00-13:00): salida anticipada por objetivo
                # (orden limite) o, si no se alcanza, se fuerza la salida en la barra
                # siguiente (hora 20) para cerrar siempre la posicion.
                target_price = entry_price * (1.0 + target_mult * entry_sigma)
                if high[i] >= target_price:
                    exits[i] = True
                    in_position = False
            elif bars_since == 2:
                # Salida forzada (tenencia maxima alcanzada sin tocar el objetivo).
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits