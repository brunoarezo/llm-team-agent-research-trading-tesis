import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mediana": (10, 60, "int"),
    "q_rango": (1.3, 3.0, "float"),
    "tercio_frac": (0.15, 0.45, "float"),
    "hold_bars": (4, 12, "int"),
}


def indicators(df, n_mediana, q_rango, tercio_frac, hold_bars):
    rng = df["high"] - df["low"]
    mediana_rng = rng.rolling(n_mediana).median()

    centro = (df["high"] + df["low"]) / 2.0
    medio_tercio = rng * tercio_frac

    dist_centro = (df["close"] - centro).abs()
    ratio_rango = rng / mediana_rng

    cierre_reabsorbido = dist_centro <= medio_tercio
    rango_extremo = ratio_rango > q_rango
    extension_baja = df["close"] < df["close"].shift(1)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rng
    out["mediana_rango"] = mediana_rng
    out["ratio_rango"] = ratio_rango
    out["centro"] = centro
    out["dist_centro"] = dist_centro
    out["medio_tercio"] = medio_tercio
    out["cierre_reabsorbido"] = cierre_reabsorbido.astype(float)
    out["rango_extremo"] = rango_extremo.astype(float)
    out["extension_baja"] = extension_baja.astype(float)
    return out


def generate_signals(df, n_mediana, q_rango, tercio_frac, hold_bars):
    ind = indicators(df, n_mediana, q_rango, tercio_frac, hold_bars)

    setup = (
        (ind["ratio_rango"] > q_rango)
        & (ind["dist_centro"] <= ind["medio_tercio"])
        & (df["close"] < df["close"].shift(1))
    )
    setup = setup.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    setup_vals = setup.values

    in_position = False
    bars_in_pos = 0
    entry_high = np.nan
    entry_low = np.nan

    for i in range(n):
        if not in_position:
            if setup_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                entry_high = high[i]
                entry_low = low[i]
        else:
            bars_in_pos += 1
            exit_now = False
            if close[i] > entry_high:
                exit_now = True
            elif close[i] < entry_low:
                exit_now = True
            elif bars_in_pos >= hold_bars:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                entry_high = np.nan
                entry_low = np.nan

    return entries, exits