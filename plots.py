"""Draw four Matplotlib figures from the backtest results."""
import csv, json, os
from pathlib import Path
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
import numpy as np


root = Path(__file__).resolve().parent
(root/'figures').mkdir(exist_ok=True)
os.chdir(root/'figures')
data = root/'btc-strategy'/'results_2025'
with (data/'hourly.csv').open(encoding='utf8',newline='') as f:
    rows=list(csv.DictReader(f))
stats=json.loads((data/'summary.json').read_text(encoding='utf8'))
assert len(rows)==8760 and stats['comparison']['common_checks']==8759
assert [round(stats["results"][k]["final_usd"],2) for k in ("fixed","adaptive","hold","aave")]==[10868.51,10842.84,10267.77,10412.99]
plt.rcParams.update({
    'font.family':'DejaVu Sans','font.size':8.1,'axes.titlesize':9.2,
    'axes.labelsize':8.1,'axes.linewidth':.6,'axes.labelpad':3,
    'axes.spines.right':False,'axes.spines.top':False,
    'axes.axisbelow':True,'lines.linewidth':1.02,'legend.fontsize':7.0,
    'legend.fancybox':False,'legend.framealpha':.98,'legend.borderpad':.32,
    'legend.handlelength':1.8,'legend.columnspacing':1.15,'legend.handletextpad':.5,
    'xtick.labelsize':7.5,'ytick.labelsize':7.5,'xtick.major.size':2.3,
    'ytick.major.size':2.3,'xtick.major.width':.55,'ytick.major.width':.55,
    'xtick.major.pad':2.2,'ytick.major.pad':2.2,'svg.hashsalt':'margin',
    'svg.fonttype':'path','path.simplify':False,'pdf.fonttype':42,
    'grid.color':'#dddddd','grid.alpha':.6,'grid.linewidth':.4
})
BLUE, ORANGE = 'tab:blue', 'tab:orange'
RULES = (('fixed','Фиксированный',BLUE),('adaptive','Адаптивный',ORANGE))

def save(fig,name):
    for ext,meta in [('svg',{'Date':None}),('pdf',{'CreationDate':None}),('png',{})]:
        fig.savefig(name+'.'+ext,metadata=meta,dpi=420)
    plt.close(fig)

def fmt(value, digits=3, signed=False):
    sign = '+' if signed and value > 0 else ''
    return sign + f'{value:.{digits}f}'.replace('.', ',').replace('-', '−')

def selection():
    with (data.parent/'stage5_candidates.csv').open(encoding='utf8',newline='') as f:
        records = list(csv.DictReader(f))
    cells = {(r['period'],int(r['days']),round(float(r['raised'])*100)):r for r in records}
    assert len(cells)==len(records)==30
    assert sum(r['passed']=='True' for r in records if r['period']=='calibration')==5
    assert all(r['passed']=='False' for r in records if r['period']=='validation')
    fig,axes = plt.subplots(1,2,figsize=(6.18,1.90))
    fig.subplots_adjust(left=.079,right=.908,bottom=.233,top=.853,wspace=.225)
    norm=Normalize(vmin=-.3,vmax=.6)
    cmap=plt.get_cmap('viridis')
    for ax,(period,name) in zip(axes,[('calibration','Калибровка'),('validation','Проверка')]):
        base=float(cells[period,3,5]['fixed_return_pct'])
        values=np.empty((3,5))
        for y,w in enumerate((3,7,14)):
            for x,u in enumerate(range(5,10)):
                r=cells[period,w,u]
                value=float(r['delta_pp'])
                assert abs(float(r['return_pct'])-base-value)<1e-8
                assert norm.vmin<=value<=norm.vmax
                values[y,x]=value
        grid=ax.pcolormesh(values,cmap=cmap,norm=norm,edgecolors='face',linewidth=.15)
        ax.invert_yaxis()
        ax.set_title(f'{name} (база {fmt(base,4)}%)',pad=5)
        ax.set_xticks(np.arange(5)+.5,[str(u) for u in range(5,10)])
        ax.set_yticks(np.arange(3)+.5,['3','7','14'])
        ax.set_xlabel('Повышенный порог, %')
        ax.set_ylabel('Окно, дней')
        ax.spines[:].set_visible(False)
        for (y,x),v in np.ndenumerate(values):
            rgb=cmap(norm(v))[:3]
            lum=sum(k*(c/12.92 if c<=.04045 else ((c+.055)/1.055)**2.4)
                    for k,c in zip((.2126,.7152,.0722),rgb))
            ax.text(x+.5,y+.5,fmt(v,signed=True),ha='center',va='center',
                    color='white' if lum<.18 else 'black',fontsize=7.6)
    cb=fig.colorbar(grid,cax=fig.add_axes([.927,.233,.014,.620]),ticks=[-.3,0,.3,.6])
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:fmt(x,1)))
    cb.ax.tick_params(labelsize=7)
    save(fig,'selection')

def timeseries(title,ylabel,xlabel):
    fig,ax=plt.subplots(figsize=(5.18,2.13))
    fig.subplots_adjust(left=.135,right=.956,top=.872,bottom=.201)
    ax.set_title(title,pad=5)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.grid()
    return fig,ax

def capital():
    fig,ax=timeseries('Стоимость портфеля при начальном капитале 10 000 долларов',
                      'Капитал, долл. США','Месяц 2025 года')
    for key,name,c in (*RULES,('hold','Без пополнений','tab:red'),('aave','Aave V3','tab:green')):
        ax.plot([10000]+[float(r[key+'_end_usd']) for r in rows],label=name,color=c,lw=.93)
    ax.set_xlim(0,8760)
    ax.set_xticks([(datetime(2025,m,1)-datetime(2025,1,1)).days*24 for m in range(1,13)],
                  'янв фев мар апр май июн июл авг сен окт ноя дек'.split())
    ax.set_yticks(range(10000,11000,200))
    ax.set_ylim(9960,10950)
    i=next(i+1 for i,r in enumerate(rows) if r['hold_liquidation']=='intrahour')
    y=float(rows[i-1]['hold_end_usd'])
    ax.scatter(i,y,color='tab:red',s=12,zorder=3)
    ax.annotate('10 июля',xy=(i,y),xytext=(i+460,y-176),fontsize=7.5,
                arrowprops=dict(arrowstyle='->',lw=.58))
    ax.legend(loc='upper left',ncol=2)
    save(fig,'capital')

def margin():
    fig,ax=timeseries('Ребалансировка 20 января 2025 года','Доля маржи, %','Время, UTC')
    d=rows[456:481]
    assert d[7]['adaptive_order']=='reduce'
    for k,name,c in RULES:
        x=[];y=[]
        for hour,r in enumerate(d):
            x.append(hour);y.append(100*float(r[k+'_alpha_before']))
            if r[k+'_order']=='reduce':
                x.append(hour);y.append(100*float(r[k+'_alpha_after_order']))
                ax.scatter([hour]*2,y[-2:],color=c,edgecolor='k',linewidth=.35,s=16,zorder=4)
                for v,digits,offset in zip(y[-2:],(2,1),[(-5,3),(-5,0)]):
                    ax.annotate(fmt(v,digits)+'%',(hour,v),xytext=offset,
                                textcoords='offset points',ha='right',va='center',fontsize=7.4)
        ax.plot(x,y,label=name,color=c)
    for k,name,c in RULES:
        label='Порог 4,5%' if k=='fixed' else 'Порог 4,5 или 7%'
        ax.step(range(25),[100*float(r[k+'_threshold']) for r in d],where='post',
                label=label,color=c,ls='--',lw=.92)
    ax.set_xticks(range(0,25,3),[f'{h:02d}:00' for h in range(0,25,3)])
    ax.set_yticks(range(0,26,5))
    ax.set_xlim(0,24);ax.set_ylim(0,27)
    ax.legend(loc='upper left',ncol=2,fontsize=6.9)
    save(fig,'margin')

def robustness():
    with (data/'scenarios.csv').open(encoding='utf8',newline='') as f:
        cases = {r['scenario']:r for r in csv.DictReader(f)}
    labels={'base':'База','double_cost':'Затраты\n×2','3d':'Окно\n3 дня',
            '14d':'Окно\n14 дней','binance_funding':'Фандинг\nBinance'}
    assert cases.keys()==labels.keys()
    for r in cases.values():
        assert float(r['danger'])==.025 and int(r['common_checks'])==8759
        assert abs(float(r['adaptive_return_pct'])-float(r['fixed_return_pct'])-float(r['delta_pp']))<1e-8
    fig,axes=plt.subplots(1,2,figsize=(6.18,1.88))
    fig.subplots_adjust(left=.074,right=.995,bottom=.206,top=.861,wspace=.213)
    x=np.arange(len(labels))
    for ax,(field,title,ylabel,top,step) in zip(axes,[
        ('min_buffer_pct','Запас до ликвидации','Минимум, %',6.25,1),
        ('return_pct','Доходность за 2025 год','Доходность, %',11.7,2)]):
        ax.set_title(title,pad=5)
        for dx,(k,name,c) in zip((-.182,.182),RULES):
            v=[float(cases[key][k+'_'+field]) for key in labels]
            assert min(v)>0 and max(v)<top
            ax.bar(x+dx,v,width=.36,label=name,color=c)
        ax.set_xticks(x,labels.values(),fontsize=7.2)
        ax.set_ylabel(ylabel)
        ax.set_yticks(np.arange(0,top,step))
        ax.set_ylim(0,top)
        ax.grid(axis='y',alpha=.38)
        ax.margins(x=.045)
        ax.legend(loc='upper left',ncol=2,fontsize=6.6,handlelength=1.35)
    axes[0].axhline(100*float(cases['base']['danger']),color='k',lw=.75,ls='--')
    save(fig,'robustness')

if __name__ == '__main__':
    selection()
    capital()
    margin()
    robustness()
