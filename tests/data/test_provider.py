"""SplitProvider: una vez congelado el corte de un instrumento, crecer los datos no lo mueve (riesgo R1)."""
import pandas as pd
import pytest

from team_agent.data.provider import SplitProvider


def marco(n: int, inicio="2018-01-01") -> pd.DataFrame:
    idx = pd.date_range(inicio, periods=n, freq="1h")
    return pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=idx)


@pytest.fixture
def congelados(tmp_path):
    return tmp_path / "splits.json"


def cargador(datos: dict):
    """`load(symbol, timeframe, source=...)` falso; `datos` es {(symbol, timeframe): DataFrame}."""
    def load(symbol, timeframe, source="broker"):
        return datos[(symbol, timeframe)]
    return load


def test_la_primera_vez_calcula_el_split_y_lo_congela(monkeypatch, congelados):
    import team_agent.data.provider as P
    monkeypatch.setattr(P, "instrumentos_validos", lambda: {"eurusd"})
    monkeypatch.setattr(P, "load", cargador({("eurusd", "1h"): marco(1000)}))
    provider = SplitProvider(ruta_congelados=congelados)
    split = provider.get("eurusd", "1h")
    assert len(split.in_sample) == 500
    assert congelados.exists()


def test_crecer_los_datos_entre_dos_corridas_no_mueve_el_corte(monkeypatch, congelados):
    import team_agent.data.provider as P
    monkeypatch.setattr(P, "instrumentos_validos", lambda: {"eurusd"})

    monkeypatch.setattr(P, "load", cargador({("eurusd", "1h"): marco(1000)}))
    original = SplitProvider(ruta_congelados=congelados).get("eurusd", "1h")

    # Otra "corrida" (otro proceso, en la práctica): el parquet creció 500 barras más.
    monkeypatch.setattr(P, "load", cargador({("eurusd", "1h"): marco(1500)}))
    posterior = SplitProvider(ruta_congelados=congelados).get("eurusd", "1h")

    assert posterior.in_sample.equals(original.in_sample)
    assert posterior.out_of_sample.equals(original.out_of_sample)
    assert posterior.cut == original.cut


def test_dentro_de_la_misma_corrida_el_cache_en_memoria_sigue_funcionando(monkeypatch, congelados):
    import team_agent.data.provider as P
    monkeypatch.setattr(P, "instrumentos_validos", lambda: {"eurusd"})
    llamadas = []

    def load(symbol, timeframe, source="broker"):
        llamadas.append((symbol, timeframe))
        return marco(1000)
    monkeypatch.setattr(P, "load", load)
    provider = SplitProvider(ruta_congelados=congelados)
    a = provider.get("eurusd", "1h")
    b = provider.get("eurusd", "1h")
    assert a is b and len(llamadas) == 1


def test_una_revision_del_historico_que_cambia_el_prefijo_congelado_es_un_error_explicito(monkeypatch, congelados):
    import team_agent.data.provider as P
    monkeypatch.setattr(P, "instrumentos_validos", lambda: {"eurusd"})
    monkeypatch.setattr(P, "load", cargador({("eurusd", "1h"): marco(1000)}))
    SplitProvider(ruta_congelados=congelados).get("eurusd", "1h")

    # Los datos "crecieron" pero además el proveedor revisó una fecha, así que la barra congelada ya no existe igual.
    revisado = marco(1500, inicio="2018-01-01 00:30")  # corrido media hora: ninguna marca de tiempo coincide
    monkeypatch.setattr(P, "load", cargador({("eurusd", "1h"): revisado}))
    with pytest.raises(ValueError, match="revis"):
        SplitProvider(ruta_congelados=congelados).get("eurusd", "1h")


def test_simbolos_y_timeframes_distintos_no_se_pisan(monkeypatch, congelados):
    import team_agent.data.provider as P
    monkeypatch.setattr(P, "instrumentos_validos", lambda: {"eurusd", "gbpusd"})
    monkeypatch.setattr(P, "load", cargador({
        ("eurusd", "1h"): marco(1000), ("eurusd", "4h"): marco(400), ("gbpusd", "1h"): marco(800),
    }))
    provider = SplitProvider(ruta_congelados=congelados)
    a, b, c = provider.get("eurusd", "1h"), provider.get("eurusd", "4h"), provider.get("gbpusd", "1h")
    assert len(a.in_sample) != len(b.in_sample) != len(c.in_sample)


def test_sin_archivo_de_congelados_previo_el_comportamiento_es_igual_que_antes(monkeypatch, tmp_path):
    # Sin nada congelado (archivo ausente), un solo símbolo se comporta igual que sin esta funcionalidad.
    import team_agent.data.provider as P
    monkeypatch.setattr(P, "instrumentos_validos", lambda: {"eurusd"})
    monkeypatch.setattr(P, "load", cargador({("eurusd", "1h"): marco(1000)}))
    from team_agent.backtesting.walk_forward import split_is_oos
    esperado = split_is_oos(marco(1000), 0.5, int(1000 * 0.01))
    obtenido = SplitProvider(ruta_congelados=tmp_path / "nuevo.json").get("eurusd", "1h")
    assert obtenido.in_sample.equals(esperado.in_sample) and obtenido.cut == esperado.cut


def test_la_primera_vez_no_congela_barras_posteriores_al_tope_del_laboratorio(monkeypatch, congelados):
    """Una combinación que nunca se congeló no puede ver datos posteriores al fin del laboratorio
    (decisions/0185): si no, un brazo nuevo vería barras que la mesa y el control no vieron y que
    además pertenecen a la ventana del test hacia adelante."""
    import team_agent.data.provider as P
    from team_agent.config import splits_congelados as C
    from team_agent.config.settings import FECHA_FINAL_LABORATORIO
    tope = pd.Timestamp(FECHA_FINAL_LABORATORIO)
    df = marco(2000, inicio=tope - pd.Timedelta(hours=1500))   # 500 barras después del tope
    monkeypatch.setattr(P, "instrumentos_validos", lambda: {"eurusd"})
    monkeypatch.setattr(P, "load", cargador({("eurusd", "1h"): df}))
    split = SplitProvider(ruta_congelados=congelados).get("eurusd", "1h")
    hasta = C.hasta_congelado("eurusd", "1h", "broker", congelados)
    assert hasta == df.loc[:tope].index[-1]
    assert split.out_of_sample.index[-1] <= tope


def test_el_tope_no_mueve_una_combinacion_ya_congelada(monkeypatch, congelados):
    """Las ya congeladas siguen en su barra, aunque esté después del tope (las tres de 15 minutos
    congeladas el 2026-10-02): cambiarlas movería estrategias ya aprobadas."""
    import team_agent.data.provider as P
    from team_agent.config import splits_congelados as C
    from team_agent.config.settings import FECHA_FINAL_LABORATORIO
    tope = pd.Timestamp(FECHA_FINAL_LABORATORIO)
    df = marco(2000, inicio=tope - pd.Timedelta(hours=1500))
    monkeypatch.setattr(P, "instrumentos_validos", lambda: {"eurusd"})
    monkeypatch.setattr(P, "load", cargador({("eurusd", "1h"): df}))
    monkeypatch.setattr(P, "FECHA_FINAL_LABORATORIO", "2100-01-01")   # congela con todo
    SplitProvider(ruta_congelados=congelados).get("eurusd", "1h")
    monkeypatch.setattr(P, "FECHA_FINAL_LABORATORIO", FECHA_FINAL_LABORATORIO)
    SplitProvider(ruta_congelados=congelados).get("eurusd", "1h")
    assert C.hasta_congelado("eurusd", "1h", "broker", congelados) == df.index[-1]
