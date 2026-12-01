import pandas as pd
import numpy as np

PARAM_SPACE = {
    "periodo": (8, 35, "int"),        # ventana para ATR(rango), media de volumen y SMA de cierre (~20)
    "k": (1.0, 3.5, "float"),         # múltiplo de rango medio para calificar expansión (~2.0)
    "vol_mult": (1.0, 2.5, "float"),  # múltiplo de volumen medio para confirmar flujo forzado (~1.5)
    "exit_bars": (3, 16, "int"),      # barras máximas en la operación antes de salida por tiempo (~8)
    "stop_mult": (0.3, 2.0, "float"), # múltiplo de rango medio (ATR) para el stop de protección (~1.0)
}


def indicators(df, periodo, k, vol_mult, exit_bars, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    prev_close = close.shift(1)

    # Rango verdadero (true range) de cada barra, usando solo datos hasta la barra actual.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Media del rango verdadero de las 'periodo' barras PREVIAS (excluye la barra actual
    # para que una barra excepcional no infle su propio umbral de comparación).
    avg_range = tr.rolling(periodo, min_periods=periodo).mean().shift(1)
    range_ratio = tr / avg_range.replace(0.0, np.nan)

    # Media móvil de cierre (filtro de tendencia bajista de corto plazo).
    close_ma = close.rolling(periodo, min_periods=periodo).mean()

    # Media de volumen de tics de las 'periodo' barras previas.
    avg_volume = volume.rolling(periodo, min_periods=periodo).mean().shift(1)
    volume_ratio = volume / avg_volume.replace(0.0, np.nan)

    # Posición del cierre dentro del rango propio de la barra (0 = mínimo, 1 = máximo).
    bar_range = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    # Punto medio de cada barra (se usa luego para la salida por reversión al centro).
    bar_midpoint = (high + low) / 2.0

    range_expansion = range_ratio > k
    lower_third = close_pos_in_range <= (1.0 / 3.0)
    below_ma = close < close_ma
    volume_expansion = volume_ratio > vol_mult

    entry_signal = (
        range_expansion.fillna(False)
        & lower_third.fillna(False)
        & below_ma.fillna(False)
        & volume_expansion.fillna(False)
    )

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["close_ma"] = close_ma
    out["avg_volume"] = avg_volume
    out["volume_ratio"] = volume_ratio
    out["close_pos_in_range"] = close_pos_in_range
    out["bar_midpoint"] = bar_midpoint
    out["entry_signal"] = entry_signal
    return out


def generate_signals(df, periodo, k, vol_mult, exit_bars, stop_mult):
    ind = indicators(df, periodo, k, vol_mult, exit_bars, stop_mult)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy(dtype=float)
    entry_sig = ind["entry_signal"].to_numpy()
    avg_range = ind["avg_range"].to_numpy(dtype=float)
    bar_midpoint = ind["bar_midpoint"].to_numpy(dtype=float)

    in_position = False
    entry_mid = 0.0
    stop_level = -np.inf
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            recovered_mid = close[i] >= entry_mid
            timed_out = bars_in_trade >= exit_bars
            stopped_out = close[i] < stop_level

            if recovered_mid or timed_out or stopped_out:
                exits.iat[i] = True
                in_position = False
        else:
            if entry_sig[i]:
                entries.iat[i] = True
                in_position = True
                bars_in_trade = 0
                entry_mid = bar_midpoint[i]
                atr_val = avg_range[i]
                if np.isnan(atr_val):
                    atr_val = 0.0
                stop_level = close[i] - stop_mult * atr_val

    return entries, exits