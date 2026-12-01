import json
from urllib.parse import quote

from team_agent.seguimiento.indice import entrada, escribir_indice, indice_series


def _serie(desde: int, r: list[float], **extra) -> dict:
    return {"paso": "1h", "origen": "2018-01-01T00:00:00", "zona": "broker",
            "outsample": {"desde": desde, "r": r}, **extra}


def test_la_ultima_barra_sale_del_origen_el_desde_y_el_largo():
    e = entrada("X", "python", _serie(24, [0.0, 0.1, 0.2]))
    # 2018-01-02 00:00 + 2 horas
    assert e == {"id": "X", "fuente": "python", "origen": "2018-01-01T00:00:00", "paso": "1h",
                 "largo": 3, "ultima_barra": "2018-01-02T02:00:00"}


def test_recorre_las_dos_carpetas_y_deshace_la_codificacion_del_id(tmp_path):
    (tmp_path / "series").mkdir()
    (tmp_path / "series-broker").mkdir()
    par = "PAR:_xauusd-xagusd_4h_582ad4d8"
    (tmp_path / "series" / (quote(par, safe="-_.!~'()") + ".json")).write_text(
        json.dumps(_serie(10, [0.0] * 5)), "utf-8")
    (tmp_path / "series" / "B.json").write_text(json.dumps(_serie(10, [0.0] * 7)), "utf-8")
    (tmp_path / "series-broker" / "B.json").write_text(
        json.dumps(_serie(12, [0.0] * 4, fuente="broker", swap={"r": [0.0] * 4})), "utf-8")

    filas = indice_series(tmp_path)
    assert [(f["id"], f["fuente"], f["largo"]) for f in filas] == [
        ("B", "python", 7), (par, "python", 5), ("B", "broker", 4)]


def test_escribe_series_json_compacto(tmp_path):
    (tmp_path / "series").mkdir()
    (tmp_path / "series" / "A.json").write_text(json.dumps(_serie(0, [0.5])), "utf-8")
    ruta = escribir_indice(tmp_path)
    assert ruta.name == "series.json"
    assert json.loads(ruta.read_text("utf-8")) == [
        {"id": "A", "fuente": "python", "origen": "2018-01-01T00:00:00", "paso": "1h",
         "largo": 1, "ultima_barra": "2018-01-01T00:00:00"}]


def test_sin_carpetas_el_indice_es_una_lista_vacia(tmp_path):
    assert indice_series(tmp_path) == []


def test_el_indice_dice_donde_empieza_el_tramo_gris_solo_si_la_serie_lo_declara():
    con = entrada("X", "python", _serie(24, [0.0, 0.1, 0.2, 0.3], **{}) | {"outsample": {"desde": 24, "corte": 26, "r": [0.0] * 4}})
    assert con["corte"] == "2018-01-02T02:00:00"      # 24 = 00:00, 26 = 02:00
    assert "corte" not in entrada("X", "python", _serie(24, [0.0, 0.1]))
