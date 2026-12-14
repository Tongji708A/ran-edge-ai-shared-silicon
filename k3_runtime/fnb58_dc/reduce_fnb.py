"""Recompute the receiver windows from saved raw HID and K3 traces. Run inside a run directory."""
import csv,json,math,struct,statistics as st,sys,hashlib
from pathlib import Path as P
id=sys.argv[1]
rows=list(csv.DictReader(open(id+'.csv')))
def frame(h):
    b=bytes.fromhex(h)
    assert len(b)==65 and b[:3]==b'\0\xaa\x04'
    crc=0x42
    for x in b[2:-1]:
        crc ^= x
        for _ in range(8):crc=((crc<<1)^(0x39 if crc&128 else 0))&255
    assert crc==b[-1]
    vi=[struct.unpack_from('<II',b,k) for k in range(3,63,15)]
    assert all(0<v<3000000 and 0<=a<=700000 for v,a in vi)
    return st.mean(v*a/1e10 for v,a in vi)
samples=[(int(r['elapsed_ms']),frame(r['hid_hex'])) for r in rows]
assert samples==sorted(samples,key=lambda p:p[0])
def q(a,x): return sorted(a)[math.ceil(len(a)*x)-1]
events=P(id+'.txt').read_text()
if '\0' in events:
    # Restored verbatim from capture stdout, original file preserved.
    assert id=='k3dc_20261212_185050' and events.count('\0')==31 and '\0'*31+'40758 end_frozen' in events
    events=events.replace('\0'*31,'35318 begin_frozen 2803668507\n')
    P('recovered.txt').write_text(events)
assert 'complete ' in events
runs=[]
beg=None
for line in events.splitlines():
    t,tag,*info=line.split()
    if tag.startswith('begin_'):
        assert beg is None
        beg=int(t),tag[6:],int(info[0])
    if not tag.startswith('end_'):continue
    start,arm,k=beg
    beg=None
    end=int(t)
    assert tag=='end_'+arm
    kt=(int(info[0])-k)/(1000 if arm in ('serial','frozen','handoff','paced') else 1e6)
    assert abs(kt-(end-start))<200,(arm,kt,end-start)
    a=[p for p in samples if start+1000<=p[0]<=end-1000]
    gaps=[y[0]-x[0] for x,y in zip(a,a[1:])]
    assert max(gaps)<140 and a[-1][0]-a[0][0]>end-start-2200
    watts=sum((x[1]+y[1])*g/2 for x,y,g in zip(a,a[1:],gaps))/sum(gaps)
    n=sum(r['arm']==arm for r in runs)
    r=dict(arm=arm,rep=n,start_ms=start,end_ms=end,frames=len(a),maxgap=max(gaps),W=round(watts,5),sample_mean_W=round(st.mean(y for _,y in a),5))
    if arm in ('serial','frozen','handoff','paced'):
        vals=[float(v) for v in open(f'{n}_{arm}.us')]
        assert len(vals)==int(info[1])==12500
        r.update(p50=q(vals,.5),p99=q(vals,.99),late=sum(x>500 for x in vals),period_us=float(info[2])/len(vals))
    elif arm in ('baseline','ai'):
        f=next(P('.').glob(f'{sum(x["arm"]!="idle" for x in runs)}_{arm}.csv'))
        data=list(csv.DictReader(f.open()))
        assert len(data)==20000 and all(int(x['slot'])==j and x['arm']==arm and int(x['decode_fail'])==0 for j,x in enumerate(data))
        phy=[int(x['phy_ns']) for x in data]
        r.update(p99=q(phy,.99)/1000,late=sum(x>500000 for x in phy),fragments=sum(int(x['ai_blocks']) for x in data),cross=sum(int(x['guard_crossings']) for x in data))
    elif arm!='idle':
        r.update(rate=float(info[1]),errors=int(info[2]),uJ=watts/float(info[1]))
    runs.append(r)
    print(arm,n,r['W'],*(f'{z}={r[z]}' for z in ('p99','late','period_us','fragments','cross','rate','errors','uJ') if z in r))
assert not beg
P('summary.json').write_text(json.dumps(dict(id=id,crc_valid_frames=len(rows),runs=runs),indent=2))
