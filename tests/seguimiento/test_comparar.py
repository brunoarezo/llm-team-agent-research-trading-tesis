import json

from team_agent.seguimiento.comparar import cargar_series, comparar, comparar_serie


def _s(desde, r):
    return {"paso": "1h", "origen": "2018-01-01T00:00:00", "outsample": {"desde": desde, "r": r}}


def test_crecio_cuando_el_prefijo_es_identico_y_hay_barras_nuevas():
    c = comparar_serie("A", "python", _s(5, [0.1, 0.2]), _s(5, [0.1, 0.2, 0.3, 0.0]))
    assert c.estado == "crecio" and c.barras_nuevas == 2 and not c.bloquea


def test_sin_novedades_cuando_es_la_misma_serie():
    c = comparar_serie("A", "broker", _s(5, [0.1, 0.2]), _s(5, [0.1, 0.2]))
    assert c.estado == "sin_novedades" and c.barras_nuevas == 0


def test_distinta_dice_en_que_posicion_cambio_el_prefijo():
    c = comparar_serie("A", "python", _s(5, [0.1, 0.2, 0.3]), _s(5, [0.1, 0.25, 0.3, 0.4]))
    assert c.estado == "distinta" and c.posicion == 1 and c.bloquea


def test_mover_el_desde_es_otra_estrategia():
    assert comparar_serie("A", "python", _s(5, [0.1]), _s(6, [0.1])).estado == "desde_movido"


def test_mas_corta_y_desaparecida_bloquean():
    assert comparar_serie("A", "python", _s(5, [0.1, 0.2]), _s(5, [0.1])).bloquea
    assert comparar_serie("A", "python", _s(5, [0.1]), None).estado == "desaparecida"


def test_una_serie_nueva_no_bloquea():
    c = comparar_serie("A", "python", None, _s(5, [0.1, 0.2]))
    assert c.estado == "nueva" and c.barras_nuevas == 2 and not c.bloquea


def test_comparar_recorre_la_union_de_ids_en_orden():
    antes = {"B": _s(1, [0.0]), "A": _s(1, [0.0])}
    despues = {"A": _s(1, [0.0, 0.1]), "C": _s(1, [0.0])}
    assert [(c.id, c.estado) for c in comparar(antes, despues, "python")] == [
        ("A", "crecio"), ("B", "desaparecida"), ("C", "nueva")]


def test_cargar_series_lee_la_carpeta_de_la_fuente(tmp_path):
    (tmp_path / "series-broker").mkdir()
    (tmp_path / "series-broker" / "X.json").write_text(json.dumps(_s(3, [0.0])), "utf-8")
    assert list(cargar_series(tmp_path, "broker")) == ["X"]
    assert cargar_series(tmp_path, "python") == {}


def test_la_ultima_barra_del_export_anterior_puede_corregirse_si_se_tolera():
    # El parquet de aprobación terminó a mitad de barra: al completarse, solo cambia el último punto.
    antes, despues = _s(5, [0.1, 0.2, 0.3]), _s(5, [0.1, 0.2, 0.35, 0.4])
    c = comparar_serie("A", "python", antes, despues, tolerar_ultimo=True)
    assert c.estado == "cola_corregida" and c.barras_nuevas == 1 and not c.bloquea
    assert comparar_serie("A", "python", antes, despues).estado == "distinta"


def test_tolerar_el_ultimo_punto_no_perdona_un_cambio_anterior():
    c = comparar_serie("A", "python", _s(5, [0.1, 0.2, 0.3]), _s(5, [0.1, 0.25, 0.3, 0.4]), tolerar_ultimo=True)
    assert c.estado == "distinta" and c.posicion == 1 and c.bloquea


def test_tolerar_el_ultimo_punto_no_perdona_un_cambio_anterior_aunque_tambien_cambie_el_ultimo():
    c = comparar_serie("A", "python", _s(5, [0.1, 0.2, 0.3]), _s(5, [0.1, 0.25, 0.35, 0.4]), tolerar_ultimo=True)
    assert c.estado == "distinta" and c.posicion == 1


def test_tolerar_no_cambia_el_resultado_cuando_el_prefijo_es_identico():
    c = comparar_serie("A", "python", _s(5, [0.1, 0.2]), _s(5, [0.1, 0.2, 0.3]), tolerar_ultimo=True)
    assert c.estado == "crecio" and c.barras_nuevas == 1


def test_comparar_tolera_solo_los_ids_indicados():
    antes = {"A": _s(1, [0.0, 0.1]), "B": _s(1, [0.0, 0.1])}
    despues = {"A": _s(1, [0.0, 0.15, 0.2]), "B": _s(1, [0.0, 0.15, 0.2])}
    estados = {c.id: c.estado for c in comparar(antes, despues, "python", toleradas={"A"})}
    assert estados == {"A": "cola_corregida", "B": "distinta"}
