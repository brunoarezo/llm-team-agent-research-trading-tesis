import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_drop": (2, 4, "int"),
    "k_sigma": (2.0, 3.0, "float"),
    "pico_mult": (2.0, 4.0, "float"),
    "hold_bars": (4, 12, "int"),
}


def indicators(df, n_drop, k_sigma, pico_mult, hold_bars):
    close = df["close"]
    volume = df["volume"]

    # Retorno acumulado de las últimas n_drop barras (sin usar futuro).
    ret_n = close.pct_change(n_drop)

    # Desviación estándar de ese retorno de n_drop barras, medida sobre 200 barras pasadas.
    std_n = ret_n.rolling(window=200, min_periods=50).std()

    # Umbral de caída (negativo).
    drop_threshold = -k_sigma * std_n

    # Volumen máximo dentro de la ventana de n_drop barras (incluye la barra actual).
    vol_peak_window = volume.rolling(window=n_drop, min_periods=n_drop).max()

    # Mediana de volumen de las 100 barras previas a la ventana de caída.
    # Se usa shift(n_drop) para que la mediana no incluya ninguna barra de la ventana de caída actual.
    vol_median_prior = volume.shift(n_drop).rolling(window=100, min_periods=50).median()

    # Ratio del pico de volumen de la cascada respecto a la mediana previa.
    vol_peak_ratio = vol_peak_window / vol_median_prior

    # Volumen de la barra actual (última barra cerrada).
    vol_current = volume

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["std_n"] = std_n
    out["drop_threshold"] = drop_threshold
    out["vol_peak_window"] = vol_peak_window
    out["vol_median_prior"] = vol_median_prior
    out["vol_peak_ratio"] = vol_peak_ratio
    out["vol_current"] = vol_current
    out["pico_mult_level"] = pico_mult
    return out


def generate_signals(df, n_drop, k_sigma, pico_mult, hold_bars):
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    ind = indicators(df, n_drop, k_sigma, pico_mult, hold_bars)

    ret_n = ind["ret_n"]
    drop_threshold = ind["drop_threshold"]
    vol_peak_window = ind["vol_peak_window"]
    vol_median_prior = ind["vol_median_prior"]

    # Condición (a): caída vertical mayor a k_sigma desviaciones.
    cond_drop = (ret_n < drop_threshold) & drop_threshold.notna()

    # Condición (b): el pico de volumen de tics dentro de la ventana de caída
    # superó pico_mult veces la mediana de volumen previa (cascada confirmada).
    cond_vol_spike = (vol_peak_window > pico_mult * vol_median_prior) & vol_median_prior.notna()

    # Condición (c): el volumen de la última barra cerrada es inferior al del
    # pico de la ventana (la cascada ya cedió, no se entra en medio del pánico).
    cond_vol_ebbing = volume < vol_peak_window

    raw_signal = cond_drop & cond_vol_spike & cond_vol_ebbing

    # Entrada en la barra siguiente a la señal (evita look-ahead).
    entry_signal = raw_signal.shift(1).fillna(False).astype(bool)

    # Precio de referencia: cierre previo al inicio del tramo de caída.
    # El tramo de caída abarca desde la barra (actual - n_drop) hasta la actual,
    # por lo que el cierre previo al inicio es el cierre en t - n_drop - 1... 
    # pero sin usar futuro: en el momento de la señal (barra t), el cierre de
    # referencia es close.shift(n_drop) en esa misma barra t (cierre anterior
    # al tramo de caída que terminó en t).
    close_before_drop = close.shift(n_drop)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    close_before_vals = close_before_drop.values
    entry_vals = entry_signal.values

    in_position = False
    bars_in_pos = 0
    ref_close = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            recovered = (not np.isnan(ref_close)) and (close_vals[i] >= ref_close)
            timed_out = bars_in_pos >= hold_bars
            if recovered or timed_out:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                ref_close = np.nan
            continue

        if entry_vals[i]:
            # El cierre previo al tramo de caída correspondiente a la barra
            # de señal (i-1), ya conocido en la barra de entrada i.
            ref = close_before_vals[i - 1] if i - 1 >= 0 else np.nan
            if not np.isnan(ref):
                entries[i] = True
                in_position = True
                bars_in_pos = 0
                ref_close = ref

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits