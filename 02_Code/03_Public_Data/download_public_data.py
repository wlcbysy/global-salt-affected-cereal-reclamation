#!/usr/bin/env python3
"""Acquire current public inputs, verify files, and retain a source/hash ledger."""
from __future__ import annotations
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import threading
import zipfile

import requests

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / '01_Data/06_Metadata_and_Data_Dictionary'
SOURCE = META / 'Public_Data_Source_Metadata'
SPATIAL = ROOT / '01_Data/04_Spatial_Data/Raw'
SUPPLY = ROOT / '01_Data/05_Material_Supply_and_Costs/Raw'
LOCK = threading.Lock()

def hashes(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):
            sha.update(b);md5.update(b)
    return sha.hexdigest(),md5.hexdigest()

def fetch(job):
    path=ROOT/job['path'];path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        sha,md5=hashes(path)
        if (job.get('size') is None or path.stat().st_size==job['size']) and (job.get('md5') is None or md5==job['md5']):
            return {**job,'bytes':path.stat().st_size,'sha256':sha,'actual_md5':md5,'validation':'existing_verified'}
    part=path.with_suffix(path.suffix+'.part')
    start=part.stat().st_size if part.exists() else 0
    headers={'Accept-Encoding':'identity'}
    if start:headers['Range']=f'bytes={start}-'
    with requests.get(job['url'],headers=headers,timeout=(20,90),stream=True) as r:
        r.raise_for_status()
        append=start>0 and r.status_code==206
        if append:assert r.headers.get('Content-Range','').startswith(f'bytes {start}-')
        total=start if append else 0;checkpoint=total
        with part.open('ab' if append else 'wb') as f:
            for block in r.iter_content(1024*1024):
                if block:
                    f.write(block);total+=len(block)
                    if total-checkpoint>=64*1024*1024:
                        with LOCK:print(json.dumps({'progress':path.name,'MB':round(total/1e6,1)}),flush=True)
                        checkpoint=total
    if job.get('size') is not None:assert part.stat().st_size==job['size'],(path,part.stat().st_size,job['size'])
    sha,md5=hashes(part)
    if job.get('md5'):assert md5==job['md5'],(path,md5)
    if path.suffix=='.zip':assert zipfile.is_zipfile(part),path
    part.replace(path)
    with LOCK:print(json.dumps({'downloaded':path.name,'MB':round(path.stat().st_size/1e6,2),'checksum':bool(job.get('md5'))}),flush=True)
    return {**job,'bytes':path.stat().st_size,'sha256':sha,'actual_md5':md5,'validation':'size_and_md5' if job.get('md5') else 'file_and_sha256'}

def main():
    salt=json.loads((SOURCE/'salinity_2020_zenodo.json').read_text())
    jobs=[]
    for f in salt['files']:
        if f['key'] in ['ECe_2020.tif','ESP_2020.tif']:
            jobs.append(dict(dataset='ECe_ESP_2020',version='Zenodo 16430116 v2.0',url=f['links']['self'],path=str((SPATIAL/'Salinity_2020'/f['key']).relative_to(ROOT)),size=f['size'],md5=f['checksum'].split(':')[1],source_page='https://zenodo.org/records/16430116',citation_doi='10.5281/zenodo.16430116',year=2020,scale_factor=.001))
    spam_links={
        'physical_area':('ubus2gp4u09133trryaai','5wzkn6dtyqq8g8i2xpy49f5wp'),
        'harvested_area':('sw2z9pimrkqqv71pqf5z8','e11l395kofek5233pj4e1t9wf'),
        'production':('euolvnpdooxhd5ljskl4q','mttc09xhfr4m1zsd4ik40wvz1')}
    for variable,(file_id,key) in spam_links.items():
        name=f'spam2020V2r2_global_{variable}.geotiff.zip'
        jobs.append(dict(dataset='SPAM2020_'+variable,version='2020 V2r2; official Data Center updated 2026-05-05',url=f'https://www.dropbox.com/scl/fi/{file_id}/{name}?rlkey={key}&dl=1',path=str((SPATIAL/'SPAM2020'/name).relative_to(ROOT)),source_page='https://www.mapspam.info/data/',citation_doi='10.7910/DVN/SWPENT',year=2020))
    jobs.append(dict(dataset='FAOSTAT_producer_prices',version='official bulk manifest updated 2026-10-09',url='https://bulks-faostat.fao.org/production/Prices_E_All_Data_(Normalized).zip',path=str((SUPPLY/'FAOSTAT/Prices_E_All_Data_(Normalized).zip').relative_to(ROOT)),source_page='https://www.fao.org/faostat/en/#data/PP'))
    jobs.append(dict(dataset='FAOSTAT_country_crosswalk',version='current official QCL bulk export; area-code lookup',url='https://bulks-faostat.fao.org/production/Production_Crops_Livestock_E_All_Data_(Normalized).zip',path=str((SUPPLY/'FAOSTAT/Production_Crops_Livestock_E_All_Data_(Normalized).zip').relative_to(ROOT)),source_page='https://www.fao.org/faostat/en/#data/QCL'))
    jobs.append(dict(dataset='Natural_Earth',version='5.1.1, 110m country polygons',url='https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip',path=str((SPATIAL/'Natural_Earth/ne_110m_admin_0_countries.zip').relative_to(ROOT)),source_page='https://www.naturalearthdata.com/downloads/110m-cultural-vectors/110m-admin-0-countries/'))
    acquired=[];errors=[]
    # Small files run alongside two core salinity layers.
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(fetch,j):j for j in jobs}
        for future in concurrent.futures.as_completed(futures):
            try:acquired.append(future.result())
            except Exception as exc:
                errors.append({'dataset':futures[future]['dataset'],'error':str(exc)})
                print(json.dumps(errors[-1]),flush=True)
    for j in acquired[:]:
        p=ROOT/j['path']
        if j['dataset'].startswith('SPAM2020_'):
            with zipfile.ZipFile(p) as z:
                members=[n for n in z.namelist() if re.search(r'_(RICE|WHEA|MAIZ)_[AIR]\.tif$',n,re.I)]
                assert len(members)==9,(p,members)
                for member in members:
                    out=p.parent/Path(member).name
                    data=z.read(member)  # ZIP CRC checked by zipfile.
                    out.write_bytes(data)
                    acquired.append(dict(dataset=j['dataset'],version=j['version'],path=str(out.relative_to(ROOT)),url=j['url'],archive_member=member,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),validation='zip_member_crc_pass',year=2020,source_page=j['source_page'],citation_doi=j['citation_doi']))
        elif j['dataset']=='Natural_Earth':
            with zipfile.ZipFile(p) as z:
                for name in z.namelist():
                    if '/' not in name and name.endswith(('.shp','.shx','.dbf','.prj','.cpg','.txt','.html')):(p.parent/name).write_bytes(z.read(name))
        elif j['dataset']=='FAOSTAT_country_crosswalk':
            with zipfile.ZipFile(p) as z:
                name=next(n for n in z.namelist() if n.endswith('AreaCodes.csv'))
                data=z.read(name);out=p.parent/'QCL_AreaCodes.csv';out.write_bytes(data)
                acquired.append(dict(dataset=j['dataset'],path=str(out.relative_to(ROOT)),url=j['url'],archive_member=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),validation='zip_member_crc_pass',source_page=j['source_page']))
    omd=json.loads((SOURCE/'omd_zenodo.json').read_text())
    for f in omd['files']:
        p=SUPPLY/'OMD'/f['key']
        if p.exists():
            sha,md5=hashes(p);assert md5==f['checksum'].split(':')[1]
            acquired.append(dict(dataset='OMD',version='Zenodo 10450921 v2',path=str(p.relative_to(ROOT)),url=f['links']['self'],bytes=p.stat().st_size,sha256=sha,actual_md5=md5,validation='size_and_md5',source_page='https://zenodo.org/records/10450921',citation_doi='10.5281/zenodo.10450921'))
    catalog=dict(as_of_date='2026-10-20',checked_at_utc=datetime.now(timezone.utc).isoformat(),sources=acquired,errors=errors,scope='2020 ECe/ESP; rice/wheat/maize by all/irrigated/rainfed systems; 3 SPAM variables; OMD resource estimates; farm-gate prices; basemap boundaries')
    metadata_urls={'salinity_2020_zenodo.json':'https://zenodo.org/api/records/16430116','omd_zenodo.json':'https://zenodo.org/api/records/10450921','SPAM2020_Readme.txt':'https://www.mapspam.info/data/','faostat_bulk_manifest.xml':'https://bulks-faostat.fao.org/production/datasets_E.xml','UN_M49_Overview.html':'https://unstats.un.org/unsd/methodology/m49/overview/'}
    catalog['source_metadata']=[{'path':str((SOURCE/name).relative_to(ROOT)),'source_url':url,'sha256':hashes(SOURCE/name)[0]} for name,url in metadata_urls.items() if (SOURCE/name).exists()]
    (META/'Public_Data_Catalog.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'acquired_entries':len(acquired),'errors':errors},ensure_ascii=False),flush=True)
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
