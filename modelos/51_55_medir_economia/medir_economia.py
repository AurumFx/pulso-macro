"""Modelos 51-55 · medir la economia antes del dato oficial.  REGLAS FIJADAS ANTES DE VER RESULTADOS (22 dic 2026)

Fuera de muestra, ventana creciente. Referencia = solo la historia conocida del propio dato. Modelo = referencia + señal.
 A  error cuadratico al menos un 10 % menor y Clark-West p < 0,05 (Newey-West, 3 retardos)
 B  mejora en las dos mitades; en los paneles, ademas, en al menos 2/3 de las series
 C  mejora > 0 y p < 0,05 quitando la crisis de 2008 (sep-08 a jun-09) y la covid (mar-20 a jun-21); en 55, quitando 2022
51 Comercio mundial (volumen, CPB)      y = 100·ln(V_m/V_m-2)  señal: exportaciones en USD de Corea, China y Japon (media)
52 Exportaciones de G10 (volumen, CPB)  zona euro, EE. UU., Reino Unido y otras avanzadas; misma señal que 51
53 Produccion industrial (volumen, CPB) mundo, zona euro, EE. UU., Reino Unido, Japon y otras avanzadas; misma señal
54 Salarios de EE. UU. (BEA)            y = 100·Δln salarios_m   señal: retenciones diarias del Tesoro por dia habil, interanual
55 Vacantes (EE. UU., Canada, R. Unido) y = 100·ln(V_m/V_m-2)  señal: ofertas de Indeed (media del mes)
Dia de la estimacion en 51-53: dia ~20 del mes m+1; el CPB llega entonces a m-2. Datos revisados, no en tiempo real."""
import json, sys, urllib.request, numpy as np, pandas as pd
from math import erfc, sqrt
L=lambda s:100*np.log(s)
def cpb(hoja,cods):
    d=pd.read_excel('cpb.xlsx',sheet_name=hoja,header=None,engine='calamine')
    f=pd.PeriodIndex([str(x).replace('m','-') for x in d.iloc[3,5:]],freq='M'); d=d.set_index(2)
    return pd.DataFrame({k:pd.Series(d.loc[c].iloc[4:].astype(float).values,index=f) for k,c in cods.items()})
def expo():
    d=pd.read_csv('kei.csv'); d=d[(d.UNIT_MEASURE=='USD')&d.REF_AREA.isin(['KOR','CHN','JPN'])]
    p=d.pivot(index='TIME_PERIOD',columns='REF_AREA',values='OBS_VALUE'); p.index=pd.PeriodIndex(p.index,freq='M'); return p
def tesoro():
    B='https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/'
    out=[]
    for u,k in ((B+'federal_tax_deposits?filter=tax_deposit_type:eq:Withheld%20Income%20and%20Employment%20Taxes','tax_deposit_today_amt'),
                (B+'deposits_withdrawals_operating_cash?filter=transaction_type:eq:Deposits,transaction_catg:eq:Taxes%20-%20Withheld%20Individual/FICA','transaction_today_amt')):
        r=json.load(urllib.request.urlopen(u+'&page%5Bsize%5D=10000&sort=record_date',timeout=120)); assert r['meta']['total-pages']==1
        out+=[(x['record_date'],float(x[k])) for x in r['data']]
    s=pd.DataFrame(out,columns=['f','v']).drop_duplicates('f',keep='last').set_index('f').v; s.index=pd.to_datetime(s.index); return s.sort_index()
def indeed(k):
    d=pd.read_csv(f'ind_{k}.csv',parse_dates=['date']); d=d[d.variable=='total postings'].set_index('date')['indeed_job_postings_index_SA']; g=d.groupby(d.index.to_period('M')); return g.mean()[g.size()>=20]
def dbn(f):
    s=json.load(open(f))['series']['docs'][0]; return pd.to_numeric(pd.Series(s['value'],index=pd.PeriodIndex(s['period'],freq='M')),errors='coerce').dropna()
def nw(x,l=3):
    x=np.asarray(x,float); e=x-x.mean(); n=len(x); v=e@e/n+2*sum((1-k/(l+1))*(e[k:]@e[:-k])/n for k in range(1,l+1)); return x.mean()/sqrt(v/n)
def oos(y,ref,sen,ini,mt):
    D=pd.concat([y.rename('y'),ref,sen],axis=1); listo=D[list(ref)+list(sen)].dropna(); T=D.dropna(); r=[]
    h=2 if getattr(y,'h',2)==2 else 1
    for t in listo.index:
        tr=T[T.index<=t-h]                       # solo objetivos ya publicados
        if len(tr)<mt or t<ini: continue
        f=[]
        for c in(list(ref),list(ref)+list(sen)):
            A=np.column_stack([np.ones(len(tr)),tr[c]]); b=np.linalg.lstsq(A,tr.y,rcond=None)[0]; f.append(b[0]+listo.loc[t,c].values@b[1:])
        r.append((t,D.y.get(t,np.nan),*f))
    return pd.DataFrame(r,columns=['m','y','f0','f1']).set_index('m')
def cw(R):
    f=(R.y-R.f0)**2-((R.y-R.f1)**2-(R.f0-R.f1)**2); f=f.groupby(level=0).mean() ; t=nw(f); return t,.5*erfc(t/sqrt(2))
mej=lambda R:100*(1-((R.y-R.f1)**2).sum()/((R.y-R.f0)**2).sum())
def crisis(i): P=lambda a:pd.Period(a,'M'); return ((i>=P('2008-09'))&(i<=P('2009-06')))|((i>=P('2020-03'))&(i<=P('2021-06')))
def veredicto(n,nom,Rs,fuera):
    N={k:R.dropna()/ (R.y.std() if len(Rs)>1 else 1) for k,R in Rs.items()}; P=pd.concat(N.values())
    m,(t,p)=mej(P),cw(P); f=np.sort(P.index.unique()); c=f[len(f)//2]; h=(mej(P[P.index<c]),mej(P[P.index>=c])); S=P[~fuera(P.index)]; mc,(tc,pc)=mej(S),cw(S)
    por={k:round(mej(R),1) for k,R in N.items()}; A=m>=10 and p<.05; B=min(h)>0 and sum(v>0 for v in por.values())>=2/3*len(por); C=mc>0 and pc<.05
    print(f"\n{n} {nom}: {'APROBADO' if A and B and C else 'NO PASA'} | mejora {m:.1f} % CW t {t:.2f} p {p:.5f} | mitades {h[0]:.1f}/{h[1]:.1f} (corte {c}) | C {mc:.1f} % p {pc:.4f} | A{A:d} B{B:d} C{C:d} | meses {len(f)}")
    if len(por)>1: print('   ',por)
    for k,R in Rs.items(): print('   ',k,'| ultimas:',' ; '.join(f"{i} est {r.f1:+.1f} dato {r.y:+.1f}" for i,r in R.tail(4).iterrows()))
    return dict(n=n,modelo=nom,aprobado=A and B and C,mejora=m,t=t,p=p,m1=h[0],m2=h[1],mc=mc,pc=pc)
def h2(V,s,ini='2008-01',mt=60):
    l,x=L(V),L(s); full=l.reindex(l.index.union(x.index)); 
    y=full-full.shift(2); ref=pd.DataFrame({'y1':full.shift(2)-full.shift(3),'y2':full.shift(3)-full.shift(4)}); x=x.reindex(full.index)
    return oos(y,ref,pd.DataFrame({'s':x-x.shift(2),'s1':x.shift(2)-x.shift(3)}),pd.Period(ini,'M'),mt)
def h2m(V,X,**k):
    g=np.exp(np.log(X).mean(axis=1)); return h2(V,g[X.notna().all(axis=1)],**k)
if __name__=='__main__':
    X=expo(); out=[]
    v=cpb('trade_out',{'mundo':'tgz_w1_qnmi_sn','zona euro':'xgz_e6_qnmi_sn','EE. UU.':'xgz_us_qnmi_sn','R. Unido':'xgz_gb_qnmi_sn','otras avanzadas':'xgz_r2_qnmi_sn'})
    out.append(veredicto(51,'comercio mundial',{'mundo':h2m(v.mundo,X)},crisis))
    out.append(veredicto(52,'exportaciones G10',{k:h2m(v[k],X) for k in v if k!='mundo'},crisis))
    q=cpb('inpro_out',{'mundo':'ipz_w1_qnmi_sp','zona euro':'ipz_e6_qnmi_sp','EE. UU.':'ipz_us_qnmi_sp','R. Unido':'ipz_gb_qnmi_sp','Japon':'ipz_jp_qnmi_sp','otras avanzadas':'ipz_r2_qnmi_sp'})
    out.append(veredicto(53,'produccion industrial',{k:h2m(q[k],X) for k in q},crisis))
    w=dbn('bea1.json'); t=tesoro(); g=t.groupby(t.index.to_period('M')); d=(g.sum()/g.size())[1:]; d=d[:-1] if t.index[-1].day<27 else d
    print('\nBEA hasta',w.index[-1],'Tesoro',d.index[0],d.index[-1]); lw=L(w); lw=lw.reindex(lw.index.union(d.index)); y=lw.diff(); y.h=1; gi=(L(d)-L(d).shift(12)).reindex(lw.index)
    out.append(veredicto(54,'salarios EE. UU.',{'EE. UU.':oos(y,pd.DataFrame({'y1':y.shift(1),'y2':y.shift(2),'w12':(lw-lw.shift(12)).shift(1)}),pd.DataFrame({'g':gi,'g1':gi.shift(1)}),pd.Period('2012-01','M'),60)},crisis))
    ca=pd.Series({x['refPer'][:7]:x['value'] for x in json.load(open('ca.json'))[0]['object']['vectorDataPoint']}); ca.index=pd.PeriodIndex(ca.index,freq='M')
    ca=ca.dropna().astype(float); ca=ca.reindex(pd.period_range(ca.index[0],ca.index[-1],freq='M'))
    uk=[l.strip().strip('"').split('","') for l in open('ap2y.csv')]; uk=pd.Series({pd.Period(pd.to_datetime(a[0],format='%Y %b'),'M'):float(a[1]) for a in uk if len(a)==2 and len(a[0])==8 and a[0][:4].isdigit() and a[0][5]!='Q'})
    us=dbn('jolts.json'); I={k:indeed(k) for k in('US','CA','GB')}; I['GB']=I['GB'].rolling(3,center=True).mean().dropna()
    out.append(veredicto(55,'vacantes',{'EE. UU.':h2(us,I['US'],ini='2022-07',mt=20),'Canada':h2(ca,I['CA'],ini='2022-07',mt=20),'R. Unido':h2(uk,I['GB'],ini='2022-07',mt=20)},lambda i:i.year==2022))
    pd.DataFrame(out).round(4).to_csv('veredictos_51_55.csv',index=False)
