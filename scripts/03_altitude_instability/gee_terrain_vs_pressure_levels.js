/*******************************************************************************
 * Reviewer 2, comment 8 — ERA5 pressure levels vs terrain at Gurushikhar
 *
 * For each ERA5 pressure level used in the paper (1000, 900, 850 hPa, plus
 * 825 hPa as the station-equivalent level) this script reports:
 *   - % of the REAL terrain (30 m DEM) in the ERA5 analysis box that lies
 *     ABOVE the level's height  -> "900 hPa ~1.0 km; X % of the box is higher"
 *   - % of ERA5's OWN model terrain above the level (is the level underground
 *     in the model?)
 *   - height of the level above ERA5 ground and below the station
 * plus a hypsometric curve (% of box area above each height) for a SI figure.
 *
 * Run in the GEE Code Editor. Results print to the Console; the tables are
 * also queued as CSV exports (Tasks tab).
 ******************************************************************************/

// =============================================================================
// INPUTS — edit these
// =============================================================================

var STATION = {name: 'Gurushikhar', lat: 24.65, lon: 72.77, elev_m: 1722};

// Geopotential height of each ERA5 pressure level over the box (m a.s.l.)
// = z / 9.80665.
// !! PLACEHOLDERS: 4-point mean from ONE ERA5 time (2023-04-15 06 UTC).
// !! Replace with the March–May 2023 mean (and SD) from the ERA5 download (era5_level_heights_MAM2023.py)
// !! (add 'geopotential' to the pressure-level request). Day-to-day spread
// !! is a few tens of metres, so the placeholders are close but not final.
var LEVELS = [
  {name: '1000 hPa', z: 101},
  {name: '900 hPa',  z: 1032},
  {name: '850 hPa',  z: 1531},
  {name: '825 hPa',  z: 1788}
];

// ERA5 model orography (geopotential_at_surface / 9.80665, m a.s.l.) at the
// native 0.25° grid points around the site (from ERA5 invariant field).
var ERA5_OROG = [
  {lat: 24.75, lon: 72.50, h: 279}, {lat: 24.75, lon: 72.75, h: 358},
  {lat: 24.75, lon: 73.00, h: 447},
  {lat: 24.50, lon: 72.50, h: 299}, {lat: 24.50, lon: 72.75, h: 379},
  {lat: 24.50, lon: 73.00, h: 441}
];

// Analysis boxes. The analysis averages the 4 ERA5 points at
// 24.52 / 24.77 N and 72.65 / 72.90 E.
//  Box A = the 0.25° square spanned by those 4 points (the manuscript's box)
//  Box B = the footprint of the 4 ERA5 cells (each point ± 0.125°), i.e. the
//          area the averaged ERA5 values actually represent
var BOXES = [
  {name: 'A_0.25deg_between_ERA5_points',
   geom: ee.Geometry.Rectangle([72.65, 24.52, 72.90, 24.77], null, false)},
  {name: 'B_0.5deg_ERA5_cell_footprint',
   geom: ee.Geometry.Rectangle([72.525, 24.395, 73.025, 24.895], null, false)}
];

var SCALE = 30;   // m

// DEMs: Copernicus GLO-30 (same as Fig. 1) and SRTM as a cross-check
var DEMS = [
  {name: 'COP-GLO30',
   img: ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic()
          .rename('elev')},
  {name: 'SRTM-1s',
   img: ee.Image('USGS/SRTMGL1_003').select('elevation').rename('elev')}
];

// =============================================================================
// ERA5 orography summary (client side)
// =============================================================================

var era5Mean = ERA5_OROG.reduce(function(s, p) { return s + p.h; }, 0) /
               ERA5_OROG.length;
var era5Max = Math.max.apply(null, ERA5_OROG.map(function(p) { return p.h; }));
var era5Min = Math.min.apply(null, ERA5_OROG.map(function(p) { return p.h; }));
print('ERA5 model orography around site (m): min ' + era5Min + ', mean ' +
      era5Mean.toFixed(0) + ', max ' + era5Max);
print('Station elevation ' + STATION.elev_m + ' m -> ERA5 terrain deficit ~' +
      (STATION.elev_m - era5Mean).toFixed(0) + ' m');

function pctEra5Above(z) {
  var n = ERA5_OROG.filter(function(p) { return p.h > z; }).length;
  return 100 * n / ERA5_OROG.length;
}

// =============================================================================
// DEM check at the station (coordinates are rounded, so also look at the
// highest point within 1 km)
// =============================================================================

var stnPt = ee.Geometry.Point([STATION.lon, STATION.lat]);
DEMS.forEach(function(d) {
  var atPt = d.img.reduceRegion({reducer: ee.Reducer.first(), geometry: stnPt,
                                 scale: SCALE});
  var max1k = d.img.reduceRegion({reducer: ee.Reducer.max(),
                                  geometry: stnPt.buffer(1000), scale: SCALE});
  print(d.name + ' elevation at station point / max within 1 km (m):',
        atPt.get('elev'), max1k.get('elev'));
});

// =============================================================================
// Level-by-level table
// =============================================================================

function levelTable(dem, demName, box) {
  var area = ee.Image.pixelArea();
  var bands = [area.rename('total')];
  LEVELS.forEach(function(L, i) {
    bands.push(dem.gt(L.z).multiply(area).rename('above_' + i));
  });
  var sums = ee.Image.cat(bands).reduceRegion({
    reducer: ee.Reducer.sum(), geometry: box.geom, scale: SCALE,
    maxPixels: 1e10});
  var total = ee.Number(sums.get('total'));

  return ee.FeatureCollection(LEVELS.map(function(L, i) {
    var pct = ee.Number(sums.get('above_' + i)).divide(total).multiply(100);
    return ee.Feature(null, {
      box: box.name,
      dem: demName,
      level: L.name,
      level_height_m: L.z,
      pct_real_terrain_above_level: pct,
      pct_ERA5_terrain_above_level: pctEra5Above(L.z),
      level_minus_ERA5_ground_m: Math.round(L.z - era5Mean),
      level_minus_station_m: L.z - STATION.elev_m,
      level_vs_ERA5_ground: L.z < era5Mean ? 'BELOW model ground (extrapolated)'
                                           : 'above model ground',
      level_vs_station: L.z < STATION.elev_m ? 'below station' : 'above station'
    });
  }));
}

function demStats(dem, demName, box) {
  var r = ee.Reducer.minMax()
    .combine(ee.Reducer.mean(), '', true)
    .combine(ee.Reducer.percentile([10, 50, 90]), '', true);
  var s = dem.reduceRegion({reducer: r, geometry: box.geom, scale: SCALE,
                            maxPixels: 1e10});
  return ee.Feature(null, s).set({box: box.name, dem: demName});
}

var levelFCs = [], statFCs = [];
BOXES.forEach(function(box) {
  DEMS.forEach(function(d) {
    var t = levelTable(d.img, d.name, box);
    levelFCs.push(t);
    statFCs.push(demStats(d.img, d.name, box));
    print('=== ' + box.name + ' | ' + d.name + ' ===', t);
  });
});

var levelsAll = ee.FeatureCollection(levelFCs).flatten();
var statsAll  = ee.FeatureCollection(statFCs);
print('Terrain statistics per box (m a.s.l.):', statsAll);

// =============================================================================
// Hypsometric curve: % of box area above each height (for an SI figure)
// =============================================================================

var HEIGHTS = [];
for (var h = 100; h <= 1800; h += 25) { HEIGHTS.push(h); }

function hypsometry(dem, demName, box) {
  var area = ee.Image.pixelArea();
  var bands = [area.rename('total')];
  HEIGHTS.forEach(function(hh) {
    bands.push(dem.gt(hh).multiply(area).rename('h' + hh));
  });
  var sums = ee.Image.cat(bands).reduceRegion({
    reducer: ee.Reducer.sum(), geometry: box.geom, scale: SCALE,
    maxPixels: 1e10});
  var total = ee.Number(sums.get('total'));
  return ee.FeatureCollection(HEIGHTS.map(function(hh) {
    return ee.Feature(null, {
      box: box.name, dem: demName, height_m: hh,
      pct_area_above: ee.Number(sums.get('h' + hh)).divide(total).multiply(100)
    });
  }));
}

var hypsoFCs = [];
BOXES.forEach(function(box) {
  var fc = hypsometry(DEMS[0].img, DEMS[0].name, box);   // COP-GLO30
  hypsoFCs.push(fc);
  print(ui.Chart.feature.byFeature(fc, 'height_m', ['pct_area_above'])
    .setOptions({
      title: 'Hypsometry, ' + box.name + ' (COP-GLO30). Levels: ' +
             LEVELS.map(function(L) { return L.name + ' ~' + L.z + ' m'; })
                   .join(', '),
      hAxis: {title: 'Height (m a.s.l.)'},
      vAxis: {title: '% of box area above height', viewWindow: {min: 0, max: 100}},
      legend: {position: 'none'}, pointSize: 2
    }));
});
var hypsoAll = ee.FeatureCollection(hypsoFCs).flatten();

// =============================================================================
// Exports (Tasks tab)
// =============================================================================

var FOLDER = 'MtAbu_Altitude';
Export.table.toDrive({collection: levelsAll, description: 'levels_vs_terrain',
  folder: FOLDER, fileFormat: 'CSV',
  selectors: ['box', 'dem', 'level', 'level_height_m',
              'pct_real_terrain_above_level', 'pct_ERA5_terrain_above_level',
              'level_minus_ERA5_ground_m', 'level_minus_station_m',
              'level_vs_ERA5_ground', 'level_vs_station']});
Export.table.toDrive({collection: statsAll, description: 'box_terrain_stats',
  folder: FOLDER, fileFormat: 'CSV'});
Export.table.toDrive({collection: hypsoAll, description: 'box_hypsometry',
  folder: FOLDER, fileFormat: 'CSV',
  selectors: ['box', 'dem', 'height_m', 'pct_area_above']});

// =============================================================================
// Map preview
// =============================================================================

var dem0 = DEMS[0].img;
Map.centerObject(BOXES[1].geom, 10);
Map.addLayer(dem0.clip(BOXES[1].geom), {min: 200, max: 1750}, 'DEM (COP-GLO30)');
var pal = ['#fee08b', '#fc8d59', '#d73027', '#7f0000'];
LEVELS.forEach(function(L, i) {
  Map.addLayer(dem0.gt(L.z).selfMask().clip(BOXES[1].geom),
               {palette: [pal[i % pal.length]]},
               'Terrain above ' + L.name + ' (' + L.z + ' m)', i === 1);
});
BOXES.forEach(function(b, i) {
  Map.addLayer(ee.Image().paint(ee.FeatureCollection([ee.Feature(b.geom)]), 0, 2),
               {palette: [i === 0 ? 'red' : 'blue']}, b.name);
});
Map.addLayer(ee.FeatureCollection(ERA5_OROG.map(function(p) {
  return ee.Feature(ee.Geometry.Point([p.lon, p.lat]), {h: p.h}); })),
  {color: 'white'}, 'ERA5 native grid points');
Map.addLayer(stnPt, {color: 'black'}, STATION.name);
