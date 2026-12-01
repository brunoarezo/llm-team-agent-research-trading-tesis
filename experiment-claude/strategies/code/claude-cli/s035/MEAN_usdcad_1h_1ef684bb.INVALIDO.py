import numpy as np
import pandas as pd

# Ventana fija (no parametrizada) para el calculo de z-score, tal como
# especifica la idea original (250 barras).
Z_WINDOW = 250
# Duracion maxima de la operacion en barras de 1h, tal como especifica la idea.
HOLD_BARS = 24

PARAM_SPACE = {
    "n_ret": (3, 12, "int"),
    "z_xti_entry": (-3.0, -1.0, "float"),
    "z_usdcad_entry": (-1.0, 1.0, "float"),
    "z_usdcad_exit": (0.2, 1.5, "float"),
    "range_pos_min": (0.3, 0.7, "float"),
}


def _find_column(df, instrument, field):
    """Busca de forma tolerante la columna de un instrumento auxiliar
    (p.ej. xtiusd) dentro de df, aceptando varias convenciones de nombre
    ('close_xtiusd', 'xtiusd_close', etc.)."""
    candidates = [
        f"{field}_{instrument}",
        f"{instrument}_{field}",
        f"{instrument}.{field}",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        cl = c.lower()
        if instrument in cl and field in cl:
            return c
    if field == "close" and instrument in df.columns:
        return instrument
    return None


def _zscore(series, window):
    mean = series.rolling(window, min_periods=window).mean()
    std = series.rolling(window, min_periods=window).std(ddof=0)
    std_safe = std.replace(0.0, np.nan)
    return (series - mean) / std_safe


def _xti_close(df, instrument="xtiusd"):
    col = _find_column(df, instrument, "close")
    if col is None:
        raise ValueError(
            "No se encontro la columna de cierre de xtiusd en el DataFrame "
            "(se esperaba algo como 'close_xtiusd' o 'xtiusd_close')."
        )
    return df[col]


def indicators(
    df,
    n_ret,
    z_xti_entry,
    z_usdcad_entry,
    z_usdcad_exit,
    range_pos_min,
):
    n_ret = int(n_ret)

    xti_close = _xti_close(df)

    xti_ret = xti_close.pct_change(n_ret)
    xti_z = _zscore(xti_ret, Z_WINDOW)

    usdcad_ret = df["close"].pct_change(n_ret)
    usdcad_z = _zscore(usdcad_ret, Z_WINDOW)

    hl_range = (df["high"] - df["low"]).replace(0.0, np.nan)
    range_pos = (df["close"] - df["low"]) / hl_range

    # Minimo de las n_ret barras PREVIAS a la barra actual (no incluye la
    # barra actual), usado como referencia de stop al entrar.
    prior_low_n = df["low"].rolling(n_ret, min_periods=n_ret).min().shift(1)

    out = pd.DataFrame(
        {
            "xti_ret": xti_ret,
            "xti_z": xti_z,
            "usdcad_ret": usdcad_ret,
            "usdcad_z": usdcad_z,
            "range_pos": range_pos,
            "prior_low_n": prior_low_n,
        },
        index=df.index,
    )
    return out


def generate_signals(
    df,
    n_ret,
    z_xti_entry,
    z_usdcad_entry,
    z_usdcad_exit,
    range_pos_min,
):
    ind = indicators(
        df,
        n_ret,
        z_xti_entry,
        z_usdcad_entry,
        z_usdcad_exit,
        range_pos_min,
    )

    entry_cond = (
        (ind["xti_z"] <= z_xti_entry)
        & (ind["usdcad_z"] <= z_usdcad_entry)
        & (ind["range_pos"] >= range_pos_min)
    ).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_raw = entry_cond.to_numpy()
    usdcad_z_vals = ind["usdcad_z"].to_numpy()
    prior_low_vals = ind["prior_low_n"].to_numpy()
    close_vals = df["close"].to_numpy()

    in_position = False
    entry_i = -1
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if entry_raw[i] and not np.isnan(prior_low_vals[i]):
                in_position = True
                entry_i = i
                stop_level = prior_low_vals[i]
                entries[i] = True
        else:
            z = usdcad_z_vals[i]
            bars_held = i - entry_i
            exit_now = False

            if not np.isnan(z) and z > z_usdcad_exit:
                exit_now = True
            elif close_vals[i] < stop_level:
                exit_now = True
            elif bars_held >= HOLD_BARS:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_i = -1
                stop_level = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits