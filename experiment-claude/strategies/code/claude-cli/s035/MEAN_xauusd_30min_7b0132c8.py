import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_bars": (2, 6, "int"),          # nº de barras de 30min sobre las que se mide el retorno acumulado previo al fixing
    "lookback_days": (10, 40, "int"), # sesiones usadas para las líneas base de volatilidad y volumen
    "entry_sigma": (0.5, 3.0, "float"),  # umbral en sigmas para entrar (también magnitud del stop desde la entrada)
    "vol_mult": (0.8, 2.5, "float"),     # múltiplo de volumen medio que confirma flujo real
    "exit_sigma": (0.3, 2.5, "float"),   # umbral en sigmas de beneficio para salir antes de tiempo
}


def indicators(df, k_bars, lookback_days, entry_sigma, vol_mult, exit_sigma):
    close = df["close"]
    volume = df["volume"]

    # Retorno de una barra de 30min
    ret_1b = close.pct_change()

    # Volatilidad base: desviación típica de retornos de 30min de las últimas
    # `lookback_days` sesiones, calculada SOLO con información pasada
    # (shift(1) antes del rolling evita usar el propio retorno de la barra actual).
    sigma_baseline = ret_1b.shift(1).rolling(f"{lookback_days}D", min_periods=20).std()

    # Retorno acumulado de las últimas k_bars barras (ventana que termina en la barra actual)
    cum_return_k = close.pct_change(periods=k_bars)

    # Retorno acumulado normalizado por la volatilidad base (en unidades de sigma)
    norm_return = cum_return_k / sigma_baseline

    # Línea base de volumen: media del volumen a la MISMA hora del día en las
    # últimas `lookback_days` sesiones, excluyendo la barra actual (shift(1)).
    time_of_day = df.index.time
    vol_baseline = volume.groupby(time_of_day).transform(
        lambda s: s.shift(1).rolling(lookback_days, min_periods=5).mean()
    )
    vol_ratio = volume / vol_baseline

    # Barras cuya hora de cierre coincide (aprox.) con los fixings de Londres:
    # 10:30 (AM fixing) y 15:00 (PM fixing).
    hh = df.index.hour
    mm = df.index.minute
    is_fixing_bar = ((hh == 10) & (mm == 30)) | ((hh == 15) & (mm == 0))

    out = pd.DataFrame(
        {
            "ret_1b": ret_1b,
            "sigma_baseline": sigma_baseline,
            "cum_return_k": cum_return_k,
            "norm_return": norm_return,
            "vol_baseline": vol_baseline,
            "vol_ratio": vol_ratio,
            "is_fixing_bar": is_fixing_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_bars, lookback_days, entry_sigma, vol_mult, exit_sigma):
    ind = indicators(df, k_bars, lookback_days, entry_sigma, vol_mult, exit_sigma)
    close = df["close"]
    n = len(df)

    # Candidata de entrada: barra de fixing, con hundimiento previo >= entry_sigma
    # y volumen de tics confirmando flujo real (>= vol_mult veces su media histórica)
    candidate = (
        (ind["is_fixing_bar"] > 0.5)
        & (ind["norm_return"] < -entry_sigma)
        & (ind["vol_ratio"] > vol_mult)
        & ind["sigma_baseline"].notna()
        & ind["vol_baseline"].notna()
    ).to_numpy()

    close_vals = close.to_numpy()
    sigma_vals = ind["sigma_baseline"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Duración fija de la posición: barra del fixing + 2 barras de 30min (~1h después)
    hold_bars = 2

    in_position = False
    entry_price = 0.0
    entry_sigma_value = np.nan
    bars_since_entry = 0

    for t in range(n):
        if in_position:
            bars_since_entry += 1
            price_t = close_vals[t]

            if not np.isnan(entry_sigma_value) and entry_sigma_value > 0:
                ret_from_entry = (price_t - entry_price) / entry_price
                norm_from_entry = ret_from_entry / entry_sigma_value
            else:
                norm_from_entry = 0.0

            do_exit = False
            if bars_since_entry >= hold_bars:
                do_exit = True
            if norm_from_entry >= exit_sigma:
                do_exit = True
            if norm_from_entry <= -entry_sigma:
                do_exit = True

            if do_exit:
                exits[t] = True
                in_position = False
                entry_price = 0.0
                entry_sigma_value = np.nan
                bars_since_entry = 0
        else:
            if candidate[t]:
                entries[t] = True
                in_position = True
                entry_price = close_vals[t]
                entry_sigma_value = sigma_vals[t]
                bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s