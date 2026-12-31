r"""QGIS map: which Sentinel-1 scenes cover the Sindh study area, and the labelled flood area.

Builds a QGIS project with a print layout (UTM zone 42N, latitude-longitude grid, scale bar,
north arrow, legend, inset map, credits), exports it to PNG and saves the project, so the map
can be opened and edited in QGIS.

Run from the repository root with QGIS's own Python (no other packages needed):
    & "C:\Program Files\QGIS 3.44.15\bin\python-qgis-ltr.bat" qgis/make_coverage_map.py

Inputs (see data/README.md): data/raw/basemap/*, data/raw/kurosiwo/aoi/aoi.shp,
reports/scenes/sindh_2022_footprints.geojson, configs/places_sindh.csv.
Outputs: reports/figures/scene_coverage_map.png, qgis/sindh_coverage.qgz

GDAL may print "ERROR 6: The PNG driver does not support update access": QGIS tries to embed
georeferencing in the PNG after writing it. The image itself is written correctly.
"""

from __future__ import annotations

import os
import re
import sys
import zipfile
from pathlib import Path

from qgis.core import (
    QgsApplication,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsFillSymbol,
    QgsLayoutExporter,
    QgsLayoutItemLabel,
    QgsLayoutItemLegend,
    QgsLayoutItemMap,
    QgsLayoutItemMapGrid,
    QgsLayoutItemPicture,
    QgsLayoutItemScaleBar,
    QgsLayoutPoint,
    QgsLayoutSize,
    QgsLegendStyle,
    QgsLineSymbol,
    QgsMarkerSymbol,
    QgsPalLayerSettings,
    QgsPrintLayout,
    QgsProject,
    QgsRectangle,
    QgsRuleBasedRenderer,
    QgsTextBufferSettings,
    QgsTextFormat,
    QgsUnitTypes,
    QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
)
from qgis.PyQt.QtGui import QColor, QFont

ROOT = Path.cwd()
OUT_PNG = ROOT / "reports/figures/scene_coverage_map.png"
OUT_PROJECT = ROOT / "qgis/sindh_coverage.qgz"
UTM42N = QgsCoordinateReferenceSystem("EPSG:32642")
WGS84 = QgsCoordinateReferenceSystem("EPSG:4326")
MAP_BOX_LONLAT = (66.2, 25.0, 70.0, 29.1)  # west, south, east, north in degrees
MM = QgsUnitTypes.LayoutMillimeters

CHOSEN = "S1A_IW_GRDH_1SDV_20220830T012551_20220830T012616_044775_0558C6_E8B2"
NEXT_SOUTH = "S1A_IW_GRDH_1SDV_20220830T012616_20220830T012641_044775_0558C6_CC82"
ORBIT42 = "S1A_IW_GRDH_1SDV_20220827T133609_20220827T133634_044739_055782_48B2"

BLUE, ORANGE, PINK = "#0072B2", "#E69F00", "#CC79A7"


def vector(path: str, name: str, subset: str | None = None) -> QgsVectorLayer:
    layer = QgsVectorLayer(path, name, "ogr")
    if not layer.isValid():
        sys.exit(f"could not open {path}")
    if subset:
        layer.setSubsetString(subset)
    return layer


def outline(colour: str, width: float, style: str = "solid") -> QgsFillSymbol:
    return QgsFillSymbol.createSimple(
        {
            "color": "0,0,0,0",
            "outline_color": colour,
            "outline_width": str(width),
            "outline_style": style,
        }
    )


def text_format(size: float, bold: bool = False, buffer: bool = True) -> QgsTextFormat:
    fmt = QgsTextFormat()
    font = QFont("Arial")
    font.setBold(bold)
    fmt.setFont(font)
    fmt.setSize(size)
    fmt.setColor(QColor("#222222"))
    if buffer:
        buf = QgsTextBufferSettings()
        buf.setEnabled(True)
        buf.setSize(0.8)
        buf.setColor(QColor("white"))
        fmt.setBuffer(buf)
    return fmt


def build_layers(project: QgsProject) -> dict[str, QgsVectorLayer]:
    base = ROOT / "data/raw/basemap"
    footprints = str(ROOT / "reports/scenes/sindh_2022_footprints.geojson")

    provinces = vector(str(base / "geoBoundaries-PAK-ADM1.geojson"), "Provinces")
    root = QgsRuleBasedRenderer.Rule(None)
    for expr, fill, name in (
        ("\"shapeName\" ILIKE '%sindh%'", "#f7efe1", "Sindh"),
        ("ELSE", "#e6e6e6", "Other provinces"),
    ):
        sym = QgsFillSymbol.createSimple(
            {"color": fill, "outline_color": "#9a9a9a", "outline_width": "0.35"}
        )
        root.appendChild(QgsRuleBasedRenderer.Rule(sym, filterExp=expr, label=name))
    provinces.setRenderer(QgsRuleBasedRenderer(root))

    districts = vector(str(base / "geoBoundaries-PAK-ADM2.geojson"), "District borders (2019)")
    districts.renderer().setSymbol(outline("#b5b5b5", 0.18))

    rivers_zip = base / "ne_10m_rivers_lake_centerlines.zip"
    rivers = vector(f"/vsizip/{rivers_zip}/ne_10m_rivers_lake_centerlines.shp", "Rivers")
    rivers.renderer().setSymbol(QgsLineSymbol.createSimple({"color": "#5b9bd5", "width": "0.45"}))

    kurosiwo = vector(
        str(ROOT / "data/raw/kurosiwo/aoi/aoi.shp"), "Expert flood outline area (Kuro Siwo)"
    )
    kurosiwo.renderer().setSymbol(outline(ORANGE, 0.7, "dash"))

    orbit42 = vector(footprints, "Orbit 42 scene (ascending)", f"\"name\" = '{ORBIT42}'")
    orbit42.renderer().setSymbol(outline(PINK, 0.5, "dot"))
    south = vector(footprints, "Next scene on orbit 78", f"\"name\" = '{NEXT_SOUTH}'")
    south.renderer().setSymbol(outline(BLUE, 0.35, "dash"))
    chosen = vector(footprints, "Chosen scene (orbit 78, descending)", f"\"name\" = '{CHOSEN}'")
    chosen.renderer().setSymbol(outline(BLUE, 1.0))

    places_uri = (
        f"file:///{(ROOT / 'configs/places_sindh.csv').as_posix()}"
        "?delimiter=,&xField=lon&yField=lat&crs=EPSG:4326&skipLines=1"
    )
    places = QgsVectorLayer(places_uri, "Towns", "delimitedtext")
    if not places.isValid():
        sys.exit("could not open configs/places_sindh.csv")
    places.renderer().setSymbol(
        QgsMarkerSymbol.createSimple(
            {"name": "circle", "color": "#222222", "size": "1.6", "outline_color": "white"}
        )
    )
    labels = QgsPalLayerSettings()
    labels.fieldName = "name"
    labels.setFormat(text_format(8))
    labels.dist = 1.2
    places.setLabeling(QgsVectorLayerSimpleLabeling(labels))
    places.setLabelsEnabled(True)

    layers = {
        "provinces": provinces,
        "districts": districts,
        "rivers": rivers,
        "kurosiwo": kurosiwo,
        "orbit42": orbit42,
        "south": south,
        "chosen": chosen,
        "places": places,
    }
    for layer in layers.values():
        project.addMapLayer(layer)
    return layers


def add_label(layout, text, x, y, w, h, size, bold=False, colour="#222222"):
    item = QgsLayoutItemLabel(layout)
    item.setText(text)
    fmt = text_format(size, bold, buffer=False)
    fmt.setColor(QColor(colour))
    item.setTextFormat(fmt)
    item.attemptMove(QgsLayoutPoint(x, y, MM))
    item.attemptResize(QgsLayoutSize(w, h, MM))
    layout.addLayoutItem(item)
    return item


def build_layout(project: QgsProject, layers: dict[str, QgsVectorLayer]) -> QgsPrintLayout:
    layout = QgsPrintLayout(project)
    layout.initializeDefaults()
    layout.setName("Sentinel-1 coverage")
    layout.pageCollection().page(0).setPageSize(QgsLayoutSize(250, 190, MM))

    order = ["places", "chosen", "south", "orbit42", "kurosiwo", "rivers", "districts", "provinces"]
    main = QgsLayoutItemMap(layout)
    main.attemptMove(QgsLayoutPoint(14, 24, MM))
    main.attemptResize(QgsLayoutSize(150, 150, MM))
    main.setCrs(UTM42N)
    main.setLayers([layers[k] for k in order])
    main.setKeepLayerSet(True)
    to_utm = QgsCoordinateTransform(WGS84, UTM42N, project)
    main.zoomToExtent(to_utm.transformBoundingBox(QgsRectangle(*MAP_BOX_LONLAT)))
    main.setBackgroundColor(QColor("white"))
    main.setFrameEnabled(True)
    layout.addLayoutItem(main)

    grid = QgsLayoutItemMapGrid("Latitude and longitude", main)
    grid.setCrs(WGS84)
    grid.setIntervalX(1.0)
    grid.setIntervalY(1.0)
    grid.setStyle(QgsLayoutItemMapGrid.Solid)
    grid.setGridLineColor(QColor(120, 120, 120, 110))
    grid.setGridLineWidth(0.15)
    grid.setAnnotationEnabled(True)
    grid.setAnnotationFormat(QgsLayoutItemMapGrid.DecimalWithSuffix)
    grid.setAnnotationPrecision(0)
    grid.setAnnotationTextFormat(text_format(7, buffer=False))
    # UTM is tilted against the graticule, so keep each side to one kind of label.
    for side in (QgsLayoutItemMapGrid.Right, QgsLayoutItemMapGrid.Top):
        grid.setAnnotationDisplay(QgsLayoutItemMapGrid.HideAll, side)
    grid.setAnnotationDisplay(QgsLayoutItemMapGrid.LongitudeOnly, QgsLayoutItemMapGrid.Bottom)
    grid.setAnnotationDisplay(QgsLayoutItemMapGrid.LatitudeOnly, QgsLayoutItemMapGrid.Left)
    grid.setAnnotationDirection(QgsLayoutItemMapGrid.Vertical, QgsLayoutItemMapGrid.Left)
    grid.setFrameStyle(QgsLayoutItemMapGrid.ExteriorTicks)
    main.grids().addGrid(grid)

    scalebar = QgsLayoutItemScaleBar(layout)
    scalebar.setStyle("Single Box")
    scalebar.setLinkedMap(main)
    scalebar.setUnits(QgsUnitTypes.DistanceKilometers)
    scalebar.setUnitLabel("km")
    scalebar.setNumberOfSegments(4)
    scalebar.setNumberOfSegmentsLeft(0)
    scalebar.setUnitsPerSegment(25)
    scalebar.setTextFormat(text_format(7, buffer=False))
    scalebar.setBackgroundEnabled(True)
    scalebar.setBackgroundColor(QColor(255, 255, 255, 220))
    scalebar.attemptMove(QgsLayoutPoint(17, 160, MM))
    layout.addLayoutItem(scalebar)
    scalebar.update()

    arrow_svg = Path(QgsApplication.prefixPath()) / "svg/arrows/NorthArrow_02.svg"
    if arrow_svg.is_file():
        north = QgsLayoutItemPicture(layout)
        north.setPicturePath(str(arrow_svg))
        north.attemptMove(QgsLayoutPoint(151, 27, MM))
        north.attemptResize(QgsLayoutSize(10, 14, MM))
        north.setLinkedMap(main)
        layout.addLayoutItem(north)
    else:
        add_label(layout, "N", 154, 27, 8, 8, 14, bold=True)

    inset = QgsLayoutItemMap(layout)
    inset.attemptMove(QgsLayoutPoint(172, 24, MM))
    inset.attemptResize(QgsLayoutSize(72, 62, MM))
    inset.setCrs(WGS84)
    inset.setLayers([layers["provinces"]])
    inset.setKeepLayerSet(True)
    inset.zoomToExtent(QgsRectangle(60.5, 23.5, 77.9, 37.2))
    inset.setBackgroundColor(QColor("white"))
    inset.setFrameEnabled(True)
    layout.addLayoutItem(inset)
    overview = inset.overview()
    overview.setLinkedMap(main)
    overview.setFrameSymbol(
        QgsFillSymbol.createSimple(
            {"color": "0,0,0,0", "outline_color": "#c0392b", "outline_width": "0.6"}
        )
    )
    add_label(layout, "Pakistan; red box: area of the main map", 172, 87, 72, 6, 7.5)

    legend = QgsLayoutItemLegend(layout)
    legend.setLinkedMap(main)
    legend.setAutoUpdateModel(False)
    group = legend.model().rootGroup()
    group.clear()
    for key in ("chosen", "south", "orbit42", "kurosiwo", "rivers", "districts", "places"):
        group.addLayer(layers[key])
    legend.setTitle("")
    legend.setSymbolWidth(7)
    legend.setSymbolHeight(4)
    for part in (QgsLegendStyle.SymbolLabel, QgsLegendStyle.Group, QgsLegendStyle.Subgroup):
        style = legend.style(part)
        style.setTextFormat(text_format(8, buffer=False))
        legend.setStyle(part, style)
    legend.attemptMove(QgsLayoutPoint(172, 97, MM))
    legend.setResizeToContents(True)
    legend.setFrameEnabled(False)
    layout.addLayoutItem(legend)

    add_label(
        layout, "Sentinel-1 radar coverage of the Sindh study area, 2022", 8, 5, 236, 9, 14, True
    )
    add_label(
        layout,
        "One orbit-78 scene covers Larkana, Khairpur Nathan Shah, Johi and Dadu; Sentinel-1A "
        "imaged it every 12 days from May to October 2022. Map projection: UTM zone 42N.",
        8,
        13,
        236,
        8,
        8,
        colour="#444444",
    )
    add_label(
        layout,
        "Scene outlines: Copernicus Data Space catalogue (Sentinel-1A IW GRDH). Flood outline "
        "area: Kuro Siwo (Bountos et al., 2024). Boundaries: geoBoundaries 2019 (public "
        "domain). Rivers: Natural Earth. Towns: \u00a9 OpenStreetMap contributors.",
        8,
        180,
        236,
        8,
        7,
        colour="#555555",
    )
    project.layoutManager().addLayout(layout)
    return layout


def scrub_project(path: Path) -> None:
    """Remove local information QGIS writes into a saved project.

    QGIS keeps absolute paths in each layout map's layer list (even when the layers use relative
    paths) and records the Windows user name. Rewrite those so the project file can be published
    and opened from any folder.
    """
    root_win, root_posix = str(ROOT), ROOT.as_posix()

    def relative(match: re.Match) -> str:
        return match.group(1) + "../" + match.group(2).replace("\\", "/")

    with zipfile.ZipFile(path) as zf:
        members = {name: zf.read(name) for name in zf.namelist()}
    for name, data in members.items():
        if not name.endswith(".qgs"):
            continue
        text = data.decode("utf-8")
        text = text.replace(f"file:///{root_posix}/", "file:../")
        text = re.sub(
            r"(source=\"(?:/vsizip/)?)" + re.escape(root_win) + r"\\([^\"|]*)", relative, text
        )
        text = re.sub(r'saveUser(Full)?="[^"]*"', lambda m: m.group(0).split("=")[0] + '=""', text)
        if root_win in text or root_posix in text:
            sys.exit("project still contains a local path")
        members[name] = text.encode("utf-8")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)


def main() -> None:
    QgsApplication.setPrefixPath(os.environ.get("QGIS_PREFIX_PATH", ""), True)
    app = QgsApplication([], False)
    app.initQgis()
    try:
        project = QgsProject.instance()
        project.setCrs(UTM42N)
        layers = build_layers(project)
        layout = build_layout(project, layers)
        settings = QgsLayoutExporter.ImageExportSettings()
        settings.dpi = 150
        settings.generateWorldFile = False
        settings.exportMetadata = False
        OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
        result = QgsLayoutExporter(layout).exportToImage(str(OUT_PNG), settings)
        if result != QgsLayoutExporter.Success:
            sys.exit(f"export failed with code {result}")
        project.writeEntryBool("Paths", "/Absolute", False)
        metadata = project.metadata()
        metadata.setAuthor("Adan Khalid")
        project.setMetadata(metadata)
        project.write(str(OUT_PROJECT))
        scrub_project(OUT_PROJECT)
        print(f"Saved {OUT_PNG.relative_to(ROOT)} and {OUT_PROJECT.relative_to(ROOT)}")
    finally:
        app.exitQgis()


if __name__ == "__main__":
    main()
