import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (24, 240, "int"),
    "mult_sigma": (1.5, 5.0, "float"),
    "mult_tics": (1.5, 5.0, "float"),
    "frac_recuperacion": (0.3, 1.2, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, n_vol, mult_sigma, mult_tics, frac_recuperacion, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    sigma = ret.rolling(window=int(n_vol), min_periods=int(n_vol)).std()
    vol_media = volume.rolling(window=int(n_vol), min_periods=int(n_vol)).mean()

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    umbral_ret = -mult_sigma * sigma
    umbral_vol = mult_tics * vol_media

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["umbral_ret"] = umbral_ret
    out["volume"] = volume
    out["vol_media"] = vol_media
    out["umbral_vol"] = umbral_vol
    out["pos_en_rango"] = pos_en_rango
    out["rango_bar"] = rango
    return out


def generate_signals(df, n_vol, mult_sigma, mult_tics, frac_recuperacion, hold_bars):
    ind = indicators(df, n_vol, mult_sigma, mult_tics, frac_recuperacion, hold_bars)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    caida_fuerte = ind["ret"] < ind["umbral_ret"]
    volumen_alto = ind["volume"] > ind["umbral_vol"]
    sin_rebote = ind["pos_en_rango"] < (1.0 / 3.0)

    entries_raw = caida_fuerte & volumen_alto & sin_rebote & ind["ret"].notna() & ind["pos_en_rango"].notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx_pos = np.flatnonzero(entries_raw.to_numpy())

    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    low_vals = low.to_numpy()

    hold_bars_int = int(hold_bars)

    in_position = False
    exit_target_pos = -1

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    entry_set = set(entry_idx_pos.tolist())

    i = 0
    while i < n:
        if not in_position:
            if i in entry_set:
                # confirmar entrada en esta barra de caída (señal ya cerrada)
                entries_arr[i] = True
                in_position = True
                low_falla = low_vals[i]
                high_falla = high_vals[i]
                rango_falla = high_falla - low_falla
                nivel_salida = low_falla + frac_recuperacion * rango_falla
                exit_deadline_pos = i + hold_bars_int
                j = i + 1
                salida_hecha = False
                while j < n and j <= exit_deadline_pos:
                    if close_vals[j] >= nivel_salida:
                        exits_arr[j] = True
                        salida_hecha = True
                        break
                    j += 1
                if not salida_hecha:
                    j_force = min(exit_deadline_pos, n - 1)
                    if j_force > i:
                        exits_arr[j_force] = True
                    else:
                        exits_arr[min(i + 1, n - 1)] = True
                in_position = False
                i = j if j > i else i + 1
            else:
                i += 1
        else:
            i += 1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits