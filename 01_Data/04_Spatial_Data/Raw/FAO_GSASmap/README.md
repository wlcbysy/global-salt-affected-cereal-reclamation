# FAO GSASmap v1.0 全球盐渍土分类栅格

来源为 FAO 2021 年 GSASmap v1.0.0 的旧版 GloSIS 服务。获取日期为 2026-11-25。

- `GSAS0305km.tif` · 0–30 cm · [FAO WCS DescribeCoverage](http://54.229.242.119/geoserver/GSASmap/wcs?service=WCS&version=2.0.1&request=DescribeCoverage&coverageId=GSASmap__GSASmap%20%28Topsoil%29)
- `GSAS1005km.tif` · 30–100 cm · [FAO WCS DescribeCoverage](http://54.229.242.119/geoserver/GSASmap/wcs?service=WCS&version=2.0.1&request=DescribeCoverage&coverageId=GSASmap__GSASmap%20%20%28Subsoil%29)

[FAO 产品页](https://www.fao.org/global-soil-partnership/soil-data/global-map-of-salt-affected-soils-gsasmap/en) · [FAO v1.0 发布说明](https://openknowledge.fao.org/server/api/core/bitstreams/31be1fac-a057-4b6b-80ea-a4554910368c/content)

两层均为 EPSG:4326，8675 × 3330 像元，像元间距为 0.0415°（服务标称约 5 km）。保留各自的原始网格和覆盖范围。表土与底土网格的北缘相差约 0.002408°，跨层叠加前应检查对齐。

整幅下载响应截断后，通过 WCS 在原网格上分块获取并无损拼接。拼接未进行重投影、插值或重分类。全部窗口覆盖及像元值经逐块核验，并用 12 个另取的 WCS 窗口复核分块接缝和边界。归档文件为服务数据的 GeoTIFF 导出。

`GSASmap_Class_Codes.csv` 由 FAO 两层共同使用的 `GSAS-SASC` [官方图例样式](http://54.229.242.119/geoserver/GSASmap/wms?service=WMS&version=1.1.1&request=GetStyles&layers=GSASmap%3AGSASmap%20%28Topsoil%29) 转录。数值 15 表示缺失，数值 1 对应官方图例的 NONE。GeoTIFF 保留服务返回的灰阶调色表，展示颜色以 SLD 为准。

GeoTIFF SHA-256

```text
0887a432182dbc465861599662a6dbf7de02790b6f1b6f326951b729ddc82a46  GSAS0305km.tif
8df21940a2b438f5bc64077836db3b7b49f6be642e2d5ee160d46f2898b66c85  GSAS1005km.tif
```
