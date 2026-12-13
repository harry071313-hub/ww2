# ETRS89-LAEA (EPSG:3035) 정·역변환 — EPSG Guidance Note 7-2 공식 (GRS80 타원체)
import math
A=6378137.0; F=1/298.257222101; E2=2*F-F*F; E=math.sqrt(E2)
LAT0=math.radians(52.0); LON0=math.radians(10.0); FE=4321000.0; FN=3210000.0
def _q(phi):
    s=math.sin(phi); return (1-E2)*(s/(1-E2*s*s)-(1/(2*E))*math.log((1-E*s)/(1+E*s)))
QP=_q(math.pi/2); Q0=_q(LAT0); RQ=A*math.sqrt(QP/2); B0=math.asin(Q0/QP)
D=A*(math.cos(LAT0)/math.sqrt(1-E2*math.sin(LAT0)**2))/(RQ*math.cos(B0))
def fwd(lat,lon):
    phi=math.radians(lat); lam=math.radians(lon)
    b=math.asin(_q(phi)/QP); Bf=RQ*math.sqrt(2/(1+math.sin(B0)*math.sin(b)+math.cos(B0)*math.cos(b)*math.cos(lam-LON0)))
    x=FE+(Bf*D)*(math.cos(b)*math.sin(lam-LON0)); y=FN+(Bf/D)*(math.cos(B0)*math.sin(b)-math.sin(B0)*math.cos(b)*math.cos(lam-LON0))
    return x,y
def inv(x,y):
    rho=math.hypot((x-FE)/D,D*(y-FN))
    if rho<1e-9: return math.degrees(LAT0),math.degrees(LON0)
    C=2*math.asin(rho/(2*RQ)); bp=math.asin(math.cos(C)*math.sin(B0)+(D*(y-FN)*math.sin(C)*math.cos(B0))/rho)
    lam=LON0+math.atan2((x-FE)*math.sin(C),D*rho*math.cos(B0)*math.cos(C)-D*D*(y-FN)*math.sin(B0)*math.sin(C))
    phi=bp+(E2/3+31*E2**2/180+517*E2**3/5040)*math.sin(2*bp)+(23*E2**2/360+251*E2**3/3780)*math.sin(4*bp)+(761*E2**3/45360)*math.sin(6*bp)
    return math.degrees(phi),math.degrees(lam)
if __name__=='__main__':
    for n,(la,lo) in {'Lisbon':(38.72,-9.14),'Moscow':(55.75,37.62),'Oslo':(59.91,10.75),'Helsinki':(60.17,24.94),'Palermo':(38.12,13.36),'Crete':(35.3,24.9),'Brest':(48.39,-4.49),'Athens':(37.98,23.73)}.items():
        x,y=fwd(la,lo); la2,lo2=inv(x,y); print(n,round(x),round(y),round(la2-la,7),round(lo2-lo,7))
    # 기준점 검증 (EPSG 예제: 50N 5E → 3962799.45, 2999718.85)
    print(fwd(50,5))
