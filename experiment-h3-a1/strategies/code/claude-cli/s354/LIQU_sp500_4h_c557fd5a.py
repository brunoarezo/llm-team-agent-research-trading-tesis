import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (2, 6, "int"),
    "vol_win": (20, 80, "float"),
    "k_sigma": (1.0, 3.0, "float"),
    "ma_salida": (3, 20, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_barras, vol_win, k_sigma, ma_salida, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    vol_win_int = int(round(vol_win))
    n_barras_int = int(round(n_barras))
    ma_salida_int = int(round(ma_salida))

    ret1 = close.pct_change()
    ret_n = close.pct_change(n_barras_int)

    sigma_n = ret_n.rolling(vol_win_int).std()

    z_score = ret_n / sigma_n

    rango = high - low
    rango_mediana = rango.rolling(vol_win_int).median()

    ma200 = close.rolling(200).mean()
    ma_salida_serie = close.rolling(ma_salida_int).mean()

    out = pd.DataFrame(index=df.index)
    out["ret1"] = ret1
    out["ret_n"] = ret_n
    out["sigma_n"] = sigma_n
    out["z_score"] = z_score
    out["rango"] = rango
    out["rango_mediana"] = rango_mediana
    out["ma200"] = ma200
    out["ma_salida"] = ma_salida_serie
    return out


def generate_signals(df, n_barras, vol_win, k_sigma, ma_salida, hold_max):
    close = df["close"]
    ind = indicators(df, n_barras, vol_win, k_sigma, ma_salida, hold_max)

    z_score = ind["z_score"]
    rango = ind["rango"]
    rango_mediana = ind["rango_mediana"]
    ma200 = ind["ma200"]
    ma_salida_serie = ind["ma_salida"]

    cond_caida_extrema = z_score < -k_sigma
    cond_desequilibrio = rango > rango_mediana
    cond_tendencia = close > ma200

    entries_raw = cond_caida_extrema & cond_desequilibrio & cond_tendencia
    entries_raw = entries_raw.fillna(False)

    hold_max_int = int(round(hold_max))

    n = len(close)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    ma_salida_vals = ma_salida_serie.values
    entries_raw_vals = entries_raw.values

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            price = close_vals[i]
            ma_sal = ma_salida_vals[i]

            recovered_ma = (not np.isnan(ma_sal)) and (price > ma_sal)

            ret_desde_entrada = (price / entry_price - 1.0) if entry_price else np.nan
            objetivo_alcanzado = (not np.isnan(ret_desde_entrada)) and (
                ret_desde_entrada > (k_sigma / 2.0) * 0.01
            )

            tiempo_agotado = bars_in_trade >= hold_max_int

            if recovered_ma or objetivo_alcanzado or tiempo_agotado:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0

    return entries, exits