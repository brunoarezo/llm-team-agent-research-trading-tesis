import math
import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# Bitcoin 4h: impulso de la ventana regulada americana (NY 09:00-13:00 ET),
# arrastrado por el programa institucional que no cabe en 4 horas.
# ------------------------------------------------------------------

PARAM_SPACE = {
    "k_dose": (0.1, 2.5, "float"),       # umbral de dosis de impulso (en sigmas) en la barra de hora 16
    "w_sigma": (15, 150, "int"),         # ventana (en barras OPERABLES) para estimar sigma_bar
    "target_mult": (0.05, 2.0, "float"), # multiplicador de sigma para el objetivo de salida anticipada
    "hold_hours": (8, 40, "int"),        # tope de tenencia en horas de reloj
}


def _operable_sigma(df, w_sigma):
    """
    Desviacion tipica (sobre barras OPERABLES: horas 4,8,12,16,20, excluyendo
    hora 0) del retorno logaritmico intra-barra (open->close), calculada
    SOLO con barras estrictamente anteriores a la barra actual (shift(1)
    antes del rolling), para evitar cualquier fuga de informacion futura.
    """
    hour = df.index.hour
    is_operable = hour != 0

    r = np.log(df["close"] / df["open"])

    operable_idx = df.index[is_operable]
    r_op = r.loc[operable_idx]

    sigma_op = r_op.shift(1).rolling(window=w_sigma, min_periods=w_sigma).std()

    sigma_full = sigma_op.reindex(df.index).ffill()
    return sigma_full, hour


def indicators(df, k_dose, w_sigma, target_mult, hold_hours):
    sigma_bar, hour = _operable_sigma(df, w_sigma)

    ret_h16 = pd.Series(np.nan, index=df.index)
    mask16 = hour == 16
    ret_h16[mask16] = (df["close"] / df["open"] - 1.0)[mask16]

    z = ret_h16 / sigma_bar

    # nivel objetivo ilustrativo (si se entrara "ahora" con esta sigma)
    target_level = df["close"] * (1.0 + target_mult * sigma_bar * math.sqrt(5.0))

    hold_bars_offset = max(hold_hours // 4 - 1, 0)
    hold_bars_col = pd.Series(float(hold_bars_offset), index=df.index)

    out = pd.DataFrame(
        {
            "sigma_bar": sigma_bar,
            "ret_h16": ret_h16,
            "z": z,
            "target_level": target_level,
            "hold_bars_offset": hold_bars_col,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_dose, w_sigma, target_mult, hold_hours):
    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    if n == 0:
        return (
            pd.Series(entries, index=df.index),
            pd.Series(exits, index=df.index),
        )

    sigma_bar, hour = _operable_sigma(df, w_sigma)

    ret_h16 = pd.Series(np.nan, index=df.index)
    mask16 = hour == 16
    ret_h16[mask16] = (df["close"] / df["open"] - 1.0)[mask16]

    z = ret_h16 / sigma_bar

    hours = hour.values
    opens = df["open"].values
    highs = df["high"].values
    z_vals = z.values
    sigma_vals = sigma_bar.values

    hold_bars_offset = max(hold_hours // 4 - 1, 0)

    i = 0
    while i < n:
        opened = False
        if hours[i] == 20 and i >= 1 and hours[i - 1] == 16:
            z_prev = z_vals[i - 1]
            if not math.isnan(z_prev) and z_prev >= k_dose:
                sigma_entry = sigma_vals[i - 1]
                if not math.isnan(sigma_entry) and sigma_entry > 0:
                    entry_price = opens[i]
                    target_price = entry_price * (
                        1.0 + target_mult * sigma_entry * math.sqrt(5.0)
                    )

                    exit_bar = min(i + hold_bars_offset, n - 1)
                    exit_idx = exit_bar

                    for j in range(i, exit_bar + 1):
                        if hours[j] != 0 and highs[j] >= target_price:
                            exit_idx = j
                            break

                    entries[i] = True
                    exits[exit_idx] = True
                    opened = True
                    i = exit_idx + 1

        if not opened:
            i += 1

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )