import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_fixing": (10, 20, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "n_vol": (10, 60, "int"),
    "frac_rango": (0.15, 0.5, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_fixing, k_sigma, n_vol, frac_rango, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Retorno intra-barra (close/open - 1) de cada barra de 1h ya cerrada.
    ret_bar = close / open_ - 1.0

    # Volatilidad de referencia: desviacion tipica de los retornos horarios
    # de las n_vol barras previas, excluyendo la barra actual (shift(1) antes
    # de la ventana movil) -> nunca usa la propia barra ni datos futuros.
    vol_ref = ret_bar.shift(1).rolling(window=n_vol, min_periods=n_vol).std()

    # Posicion del cierre dentro del rango high-low de la propia barra
    # (0 = cierre en el minimo, 1 = cierre en el maximo).
    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng

    # Marca booleana (como float 0/1) de si la barra corresponde a la hora
    # del fixing de Londres, segun el reloj del propio dato.
    is_fix_hour = (df.index.hour == hora_fixing).astype(float)

    out = pd.DataFrame(
        {
            "ret_bar": ret_bar,
            "vol_ref": vol_ref,
            "close_pos": close_pos,
            "is_fix_hour": is_fix_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_fixing, k_sigma, n_vol, frac_rango, hold_bars):
    ind = indicators(df, hora_fixing, k_sigma, n_vol, frac_rango, hold_bars)

    is_fix = ind["is_fix_hour"].values.astype(bool)
    ret_bar = ind["ret_bar"].values
    vol_ref = ind["vol_ref"].values
    close_pos = ind["close_pos"].values
    high = df["high"].values
    close = df["close"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Condicion de "debilidad anomala" de la barra B_fix, evaluada solo con
    # datos de esa barra (ya cerrada) y con la volatilidad calculada hasta
    # la barra anterior.
    valid = ~np.isnan(vol_ref) & ~np.isnan(close_pos)
    cond_weak = (ret_bar < 0) & (np.abs(ret_bar) > k_sigma * vol_ref)
    cond_low_third = close_pos <= frac_rango
    signal_fix_bar = is_fix & valid & cond_weak & cond_low_third

    in_position = False
    pending_entry = False
    bars_held = 0
    entry_ref_high = np.nan

    for i in range(n):
        if pending_entry and not in_position:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            entry_ref_high = high[i - 1]  # maximo de la barra B_fix (i-1)
            pending_entry = False
        elif in_position:
            bars_held += 1
            if close[i] > entry_ref_high or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                entry_ref_high = np.nan

        # La senal se evalua con la barra i (B_fix) ya cerrada; la entrada
        # se materializa en la apertura de la barra siguiente (i+1).
        if not in_position and not pending_entry and signal_fix_bar[i]:
            pending_entry = True

    return entries, exits