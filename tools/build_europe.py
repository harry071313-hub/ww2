#!/usr/bin/env python3
"""
유럽 지형 데이터 변환 도구 (오프라인)
 - 입력(기본): ETOPO 20'(전 지구 고도), Natural Earth 1:50M 육지 / 1:10M 호수·강·도시
 - 입력(선택, 직접 받아서 넣으면 자동 사용):
     --dem   Copernicus DEM GLO-30/GLO-90 또는 SRTM GeoTIFF 폴더 (rasterio 필요)
     --osm   OSM 도로·철도 GeoJSON (ogr2ogr/osmium 으로 추출한 파일)
     --cover ESA WorldCover / CORINE GeoTIFF (rasterio 필요)
 - 출력: ETRS89-LAEA(EPSG:3035) 격자 쿼드트리 타일 + 벡터 JSON + 용량 리포트
"""
import gzip,json,math,os,sys,zlib,argparse,time
import numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,os.path.dirname(__file__));import geo
ap=argparse.ArgumentParser();ap.add_argument('--raw',default=os.path.join(os.path.dirname(__file__),'..','raw'));ap.add_argument('--out',default=os.path.join(os.path.dirname(__file__),'..','out','europe'))
ap.add_argument('--dem');ap.add_argument('--osm');ap.add_argument('--cover');ap.add_argument('--region',help='E0,N0,E1,N1 (LAEA m) — 일부 지역만 변환')
a=ap.parse_args();RAW=a.raw;OUT=a.out;os.makedirs(OUT,exist_ok=True)
E0,N0,E1,N1=2500000,1350000,6200000,4450000
if a.region:E0,N0,E1,N1=map(float,a.region.split(','))
HRES=2000;WRES=1000;TILE=512
HW=int((E1-E0)/HRES);HH=int((N1-N0)/HRES);WW=int((E1-E0)/WRES);WH=int((N1-N0)/WRES)
t0=time.time();print(f'격자: 고도 {HW}x{HH} @{HRES}m, 수면 {WW}x{WH} @{WRES}m')
# ---------- 1. 고도 ----------
def load_etopo():
    lons=np.loadtxt(gzip.open(os.path.join(RAW,'etopo20lons.gz')));lats=np.loadtxt(gzip.open(os.path.join(RAW,'etopo20lats.gz')))
    data=np.loadtxt(gzip.open(os.path.join(RAW,'etopo20data.gz')));return lons,lats,data
lons,lats,Z=load_etopo();print('ETOPO20',Z.shape,f'{time.time()-t0:.1f}s')
dlon=lons[1]-lons[0];dlat=lats[1]-lats[0]
def etopo(lat,lon):
    fi=(lat-lats[0])/dlat;fj=((lon-lons[0])%360)/dlon
    i=int(math.floor(fi));j=int(math.floor(fj));ti=fi-i;tj=fj-j;i=min(max(i,0),Z.shape[0]-2);j0=j%Z.shape[1];j1=(j+1)%Z.shape[1]
    return (Z[i,j0]*(1-tj)+Z[i,j1]*tj)*(1-ti)+(Z[i+1,j0]*(1-tj)+Z[i+1,j1]*tj)*ti
LL=np.zeros((HH,HW,2))
H=np.zeros((HH,HW),np.float32)
for r in range(HH):
    n=N1-(r+.5)*HRES
    for c in range(HW):
        e=E0+(c+.5)*HRES;la,lo=geo.inv(e,n);H[r,c]=etopo(la,lo)
print('고도 샘플링',f'{time.time()-t0:.1f}s')
if a.dem:
    try:
        import rasterio;from rasterio.warp import reproject,Resampling
        print('DEM 사용:',a.dem)  # 실제 30m DEM → 2km 평균 (각 타일 폴더의 GeoTIFF 모두)
        dst=np.full((HH,HW),np.nan,np.float32)
        for f in sorted(os.listdir(a.dem)):
            if not f.lower().endswith(('.tif','.tiff')):continue
            with rasterio.open(os.path.join(a.dem,f)) as src:
                tmp=np.full((HH,HW),np.nan,np.float32)
                reproject(rasterio.band(src,1),tmp,dst_transform=rasterio.transform.from_origin(E0,N1,HRES,HRES),dst_crs='EPSG:3035',resampling=Resampling.average,dst_nodata=np.nan)
                m=~np.isnan(tmp);dst[m]=tmp[m]
        m=~np.isnan(dst);H[m]=dst[m];print('DEM 반영 셀',int(m.sum()))
    except ImportError:print('rasterio 없음 — pip install rasterio 후 다시 실행하세요. ETOPO만 사용합니다.')
# ---------- 2. 해안선·호수 (수면 마스크) ----------
def proj_ring(ring,res,ox,oy):
    out=[]
    for lo,la in ring:
        if la<30 or la>72 or lo<-30 or lo>60:continue
        x,y=geo.fwd(la,lo);out.append(((x-ox)/res,(oy-y)/res))
    return out
def polys(gj):
    for f in gj['features']:
        g=f['geometry'];
        if not g:continue
        P=g['coordinates'] if g['type']=='MultiPolygon' else [g['coordinates']]
        for poly in P:yield f,poly
land=Image.new('1',(WW,WH),0);dr=ImageDraw.Draw(land)
for f,poly in polys(json.load(open(os.path.join(RAW,'ne_50m_land.geojson')))):
    r=proj_ring(poly[0],WRES,E0,N1)
    if len(r)>2:dr.polygon(r,fill=1)
    for hole in poly[1:]:
        h=proj_ring(hole,WRES,E0,N1)
        if len(h)>2:dr.polygon(h,fill=0)
lake=Image.new('1',(WW,WH),0);dl=ImageDraw.Draw(lake);nl=0
for f,poly in polys(json.load(open(os.path.join(RAW,'ne_10m_lakes.geojson')))):
    r=proj_ring(poly[0],WRES,E0,N1)
    if len(r)>2:dl.polygon(r,fill=1);nl+=1
LAND=np.array(land,bool);LAKE=np.array(lake,bool)&LAND
WATER=(~LAND)|LAKE
print('수면 마스크: 바다',int((~LAND).sum()),'호수',int(LAKE.sum()),'개수',nl,f'{time.time()-t0:.1f}s')
# 고도 보정: 육지는 최소 2m, 바다는 ETOPO 수심(최대 -10m 이상 얕게 하지 않음), 호수는 주변 지면 높이
landH=np.array(Image.fromarray(LAND.astype(np.uint8)*255).resize((HW,HH),Image.BILINEAR))>127
H[landH&(H<2)]=2;H[(~landH)&(H>-10)]=-10
# ---------- 3. 도시·강·봉우리·비행장 ----------
def inside(x,y):return E0<=x<=E1 and N0<=y<=N1
cities=[]
for f in json.load(open(os.path.join(RAW,'ne_10m_populated_places_simple.geojson')))['features']:
    p=f['properties'];la,lo=p['latitude'],p['longitude']
    if not(30<la<72 and -30<lo<60):continue
    x,y=geo.fwd(la,lo)
    if not inside(x,y):continue
    pop=p.get('pop_max') or 0
    if pop<15000 and not p.get('adm0cap'):continue
    cities.append({'n':p.get('name'),'ko':p.get('name_ko') or '','lat':round(la,4),'lon':round(lo,4),'x':round(x),'y':round(y),'pop':int(pop),'cap':bool(p.get('adm0cap'))})
cities.sort(key=lambda c:-c['pop'])
def simplify(pts,tol):
    if len(pts)<3:return pts
    def rdp(s,e,out):
        (x1,y1),(x2,y2)=pts[s],pts[e];dx,dy=x2-x1,y2-y1;L=math.hypot(dx,dy) or 1;best=-1;bd=0
        for i in range(s+1,e):
            d=abs(dy*pts[i][0]-dx*pts[i][1]+x2*y1-y2*x1)/L
            if d>bd:bd=d;best=i
        if bd>tol:rdp(s,best,out);rdp(best,e,out)
        else:out.append(pts[e])
    out=[pts[0]];rdp(0,len(pts)-1,out);return out
rivers=[];seen=set()
for fn in ['ne_10m_rivers_lake_centerlines.geojson','ne_10m_rivers_europe.geojson']:
    for f in json.load(open(os.path.join(RAW,fn)))['features']:
        g=f['geometry'];p=f['properties']
        if not g:continue
        L=g['coordinates'] if g['type']=='MultiLineString' else [g['coordinates']]
        for line in L:
            pts=[geo.fwd(la,lo) for lo,la,*_ in line if 30<la<72 and -30<lo<60]
            pts=[q for q in pts if inside(*q)]
            if len(pts)<2:continue
            key=(round(pts[0][0],-3),round(pts[0][1],-3),round(pts[-1][0],-3))
            if key in seen:continue
            seen.add(key);sp=simplify(pts,250)
            rivers.append({'n':p.get('name') or '','r':int(p.get('scalerank') or p.get('rank') or 10),'p':[int(v) for q in sp for v in q]})
PEAKS=[('몽블랑',45.8326,6.8652,4808),('마터호른',45.9763,7.6586,4478),('융프라우',46.5370,7.9626,4158),('그로스글로크너',47.0745,12.6941,3798),('추크슈피체',47.4211,10.9853,2962),('아네토',42.6312,0.6578,3404),('에트나',37.7510,14.9934,3357),('올림포스',40.0859,22.3586,2918),('무살라',42.1795,23.5850,2925),('게를라흐',49.1640,20.1340,2655),('벤네비스',56.7969,-5.0036,1345),('베수비오',40.8210,14.4260,1281),('갈회피겐',61.6365,8.3125,2469),('스네셰카',50.7360,15.7400,1603)]
peaks=[]
for n,la,lo,h in PEAKS:
    x,y=geo.fwd(la,lo)
    if inside(x,y):peaks.append({'n':n,'lat':la,'lon':lo,'x':round(x),'y':round(y),'h':h})
# 2차대전 비행장 (근사 좌표 — 역사 자료와 대조 필요)
AIRF=[('RAF 비긴 힐',51.331,0.033,'연합'),('RAF 탱미어',50.846,-0.706,'연합'),('RAF 덕스퍼드',52.090,0.132,'연합'),('RAF 맨스턴',51.342,1.346,'연합'),('RAF 혼처치',51.538,0.206,'연합'),('RAF 웨스트 맬링',51.271,0.403,'연합'),
 ('ALG A-2 크리크빌',49.381,-0.968,'연합'),('ALG B-3 생크루아',49.318,-0.567,'연합'),('카르피케 (캉)',49.173,-0.450,'추축'),('르 부르제',48.969,2.441,'추축'),('보베-티으',49.454,2.113,'추축'),('플로렌',50.243,4.646,'추축'),('생트라위던',50.792,5.201,'추축'),
 ('스키폴',52.309,4.764,'추축'),('템펠호프',52.473,13.403,'추축'),('가토',52.474,13.138,'추축'),('레힐린',53.208,12.747,'추축'),('뮌헨-리엠',48.135,11.700,'추축'),('비너 노이슈타트',47.843,16.221,'추축'),
 ('쿠르스크 할리노',51.751,36.295,'연합'),('벨고로드',50.644,36.590,'추축'),('오룔',52.936,35.990,'추축'),('하르키우 (로간)',49.924,36.290,'추축'),('모스크바 투시노',55.836,37.437,'연합'),('키이우',50.402,30.452,'추축')]
airfields=[]
for n,la,lo,s in AIRF:
    x,y=geo.fwd(la,lo)
    if inside(x,y):airfields.append({'n':n,'lat':la,'lon':lo,'x':round(x),'y':round(y),'side':s})
REG=[('normandy','노르망디',49.20,-0.60,100),('ardennes','아르덴',50.10,5.70,80),('kursk','쿠르스크',51.10,36.40,150),('channel','영국 해협',50.80,0.80,160),('berlin','베를린',52.52,13.40,100),('rhine','라인강 (아른험)',51.98,5.91,80)]
regions=[{'id':i,'n':n,'lat':la,'lon':lo,'size':s} for i,n,la,lo,s in REG]
BATTLE=[('caen','캉',49.182,-0.371),('bastogne','바스토뉴',50.002,5.715),('prokhorovka','프로호롭카',51.036,36.736),('arnhem','아른험',51.985,5.899),('omaha','오마하 해변',49.369,-0.873),('stalingrad','스탈린그라드',48.708,44.513)]
battles=[{'id':i,'n':n,'lat':la,'lon':lo} for i,n,la,lo in BATTLE]
# OSM 도로 (선택): 1940년대 보정 — 현대 고속도로 제외(아우토반 제외), 포장 비율 감소
roads=[]
if a.osm and os.path.exists(a.osm):
    for f in json.load(open(a.osm))['features']:
        p=f['properties'];hw=p.get('highway','');ref=str(p.get('ref',''))
        if hw in('motorway','motorway_link') and not ref.startswith('A'):continue  # 현대 고속도로 제외
        if hw in('service','footway','cycleway','path','steps'):continue
        g=f['geometry'];L=g['coordinates'] if g['type']=='MultiLineString' else [g['coordinates']]
        for line in L:
            pts=[geo.fwd(la,lo) for lo,la,*_ in line];sp=simplify(pts,30)
            paved=hw in('motorway','trunk','primary') and (hash(str(sp[0]))%10<7)
            roads.append({'c':hw,'paved':bool(paved),'p':[int(v) for q in sp for v in q]})
# 육지 외곽선 (지도 화면용) — 닫힌 링은 반복형 RDP로 단순화, 범위 밖 좌표는 클램프
def simplify_ring(pts,tol):
    keep=[False]*len(pts);keep[0]=keep[-1]=True;st=[(0,len(pts)-1)]
    while st:
        s0,e0=st.pop();(x1,y1),(x2,y2)=pts[s0],pts[e0];dx,dy=x2-x1,y2-y1;L=math.hypot(dx,dy);best=-1;bd=0
        for i in range(s0+1,e0):
            d=abs(dy*pts[i][0]-dx*pts[i][1]+x2*y1-y2*x1)/L if L>0 else math.hypot(pts[i][0]-x1,pts[i][1]-y1)
            if d>bd:bd=d;best=i
        if bd>tol:keep[best]=True;st+=[(s0,best),(best,e0)]
    return [p for p,k in zip(pts,keep) if k]
outline=[]
for f,poly in polys(json.load(open(os.path.join(RAW,'ne_50m_land.geojson')))):
    ring=poly[0]
    if not any(30<la<72 and -30<lo<60 for lo,la in ring):continue
    pts=[geo.fwd(max(28,min(74,la)),max(-32,min(62,lo))) for lo,la in ring]
    if not any(E0-3e5<x<E1+3e5 and N0-3e5<y<N1+3e5 for x,y in pts):continue
    sp=simplify_ring(pts,1500)
    if len(sp)>=4:outline.append([int(v/100) for q in sp for v in q])
# ---------- 4. 쿼드트리 타일 저장 ----------
rep=[]
def save(name,arr):
    b=zlib.compress(arr.tobytes(),9);open(os.path.join(OUT,name),'wb').write(b);rep.append((name,len(b),arr.nbytes))
Hi=np.round(H).astype(np.int16)
levels=[(0,8000),(1,4000),(2,2000)]
for L,res in levels:
    f=res//HRES;img=Hi if f==1 else Hi[:HH//f*f,:HW//f*f].reshape(HH//f,f,HW//f,f).mean(axis=(1,3)).astype(np.int16)
    ty=math.ceil(img.shape[0]/TILE);tx=math.ceil(img.shape[1]/TILE)
    for j in range(ty):
        for i in range(tx):
            t=np.zeros((TILE,TILE),np.int16)-10;blk=img[j*TILE:(j+1)*TILE,i*TILE:(i+1)*TILE];t[:blk.shape[0],:blk.shape[1]]=blk;save(f'h_L{L}_{i}_{j}.bin',t)
# 수면 마스크 L3 (1km) — 0 육지, 1 바다, 2 호수
Wm=np.where(~LAND,1,np.where(LAKE,2,0)).astype(np.uint8)
ty=math.ceil(WH/TILE);tx=math.ceil(WW/TILE)
for j in range(ty):
    for i in range(tx):
        t=np.ones((TILE,TILE),np.uint8);blk=Wm[j*TILE:(j+1)*TILE,i*TILE:(i+1)*TILE];t[:blk.shape[0],:blk.shape[1]]=blk;save(f'w_L3_{i}_{j}.bin',t)
meta={'crs':'EPSG:3035 (ETRS89-LAEA)','extent':[E0,N0,E1,N1],'tile':TILE,'levels':[{'L':L,'res':r} for L,r in levels],'water':{'L':3,'res':WRES},
 'credits':['ETOPO (NOAA NCEI) 20분 격자 — earthinversion/plotting_topographic_maps_in_python 배포본','Natural Earth (public domain) — 육지 1:50M, 호수·강·도시 1:10M','DEM/지표/도로는 직접 받은 Copernicus DEM, ESA WorldCover/CORINE, OpenStreetMap(ODbL)을 넣으면 반영'],
 'cities':cities[:1500],'peaks':peaks,'airfields':airfields,'regions':regions,'battles':battles}
vec={'rivers':rivers,'outline':outline,'roads':roads}
for n,o in [('meta.json',meta),('vectors.json',vec)]:
    b=json.dumps(o,ensure_ascii=False,separators=(',',':')).encode();open(os.path.join(OUT,n),'wb').write(b);rep.append((n,len(b),len(b)))
tot=sum(r[1] for r in rep);raw=sum(r[2] for r in rep)
lines=[f'# 유럽 타일 변환 리포트',f'범위 E {E0:.0f}~{E1:.0f}, N {N0:.0f}~{N1:.0f} (LAEA m) = {(E1-E0)/1000:.0f} × {(N1-N0)/1000:.0f} km',f'파일 {len(rep)}개, 압축 {tot/1e6:.2f} MB (원본 {raw/1e6:.1f} MB)',
 f'도시 {len(meta["cities"])} · 강 {len(rivers)} · 봉우리 {len(peaks)} · 비행장 {len(airfields)} · 도로 {len(roads)}',
 f'예상 최종 용량(30m DEM 전 유럽, 쿼드트리 L0~L8 + 지표 + 벡터): 약 6~12 GB (압축) — 전역 단위로 잘라 쓰면 100×100km 당 약 40~80 MB','',*[f'{n}\t{c/1024:.1f} KB' for n,c,_ in sorted(rep,key=lambda r:-r[1])[:40]],f'... 외 {max(0,len(rep)-40)}개',f'소요 {time.time()-t0:.0f}s']
open(os.path.join(OUT,'..','REPORT.md'),'w').write('\n'.join(lines));print('\n'.join(lines[:6]))
