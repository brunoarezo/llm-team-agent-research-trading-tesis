import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tramos": (2, 5, "int"),
    "caida_min_bps": (50, 450, "float"),
    "vol_mult": (0.8, 2.2, "float"),
    "ventana_vol": (24, 300, "int"),
    "hold_barras": (2, 20, "int"),
}


def indicators(df, n_tramos, caida_min_bps, vol_mult, ventana_vol, hold_barras):
    n_tramos = int(round(n_tramos))
    ventana_vol = int(round(ventana_vol))

    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    es_bajista = (close < open_).astype(float)
    bajistas_consecutivas = es_bajista.rolling(n_tramos, min_periods=n_tramos).sum()
    todas_bajistas = bajistas_consecutivas == n_tramos

    ret_tramo = close.pct_change()
    ret_acum_bps = ret_tramo.rolling(n_tramos, min_periods=n_tramos).sum() * 10000.0

    vol_tramo_sum = volume.rolling(n_tramos, min_periods=n_tramos).sum()
    mediana_vol_ventana = vol_tramo_sum.shift(n_tramos).rolling(
        ventana_vol, min_periods=max(5, ventana_vol // 4)
    ).median()
    vol_ratio = vol_tramo_sum / mediana_vol_ventana

    out = pd.DataFrame(index=df.index)
    out["todas_bajistas"] = todas_bajistas
    out["ret_acum_bps"] = ret_acum_bps
    out["vol_tramo_sum"] = vol_tramo_sum
    out["mediana_vol_ventana"] = mediana_vol_ventana
    out["vol_ratio"] = vol_ratio
    out["high_primera_barra_secuencia"] = df["high"].shift(n_tramos - 1)
    return out


def generate_signals(df, n_tramos, caida_min_bps, vol_mult, ventana_vol, hold_barras):
    n_tramos = int(round(n_tramos))
    hold_barras = int(round(hold_barras))

    ind = indicators(
        df,
        n_tramos=n_tramos,
        caida_min_bps=caida_min_bps,
        vol_mult=vol_mult,
        ventana_vol=ventana_vol,
        hold_barras=hold_barras,
    )

    condicion_cascada = (
        ind["todas_bajistas"]
        & (ind["ret_acum_bps"] < -caida_min_bps)
        & (ind["vol_ratio"] > vol_mult)
    )
    condicion_cascada = condicion_cascada.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high_ref = ind["high_primera_barra_secuencia"]

    n = len(df)
    high_arr = df["high"].values
    cond_arr = condicion_cascada.values
    high_ref_arr = high_ref.values

    i = 0
    while i < n - 1:
        if cond_arr[i]:
            entry_idx = i + 1
            entries.iloc[entry_idx] = True

            ref_high = high_ref_arr[i]
            exit_idx = None
            limite = min(entry_idx + hold_barras, n - 1)
            j = entry_idx
            while j <= limite:
                if j > entry_idx and not np.isnan(ref_high) and high_arr[j] >= ref_high:
                    exit_idx = j
                    break
                if j == limite:
                    exit_idx = j
                    break
                j += 1

            if exit_idx is not None:
                exits.iloc[exit_idx] = True
                i = exit_idx + 1
                continue
        i += 1

    return entries, exits