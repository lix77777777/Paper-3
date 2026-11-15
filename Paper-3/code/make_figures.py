import json,collections,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os; H=os.path.dirname(os.path.abspath(__file__)); D=H+'/data/'; O=H+'/../fig/'
L=lambda f:[json.loads(l) for l in open(f)]
rob=L(D+'res_robust.jsonl'); raw=L(D+'res_raw.jsonl'); n125=L(D+'res_n125.jsonl'); rate=L(D+'res_rate.jsonl')
plt.rcParams.update({'font.size':9})
val=L(D+'res_val.jsonl')
names=[('par-gram','parallel (normalized)','o-'),('seq','sequential','s--'),('raw','raw relaxed, $w=1/2$','^-'),('hat','normalized relaxed, $w=1/2$','v:')]
fig,ax=plt.subplots(2,3,figsize=(9.5,4.0),sharey=True,sharex='col')
for row,(key,lab) in enumerate((('itH','best half-update (H)'),('itW','full iterate (W)'))):
    for a,r in zip(ax[row],(4,6,8)):
        for meth,name,sty in names:
            g=collections.defaultdict(list)
            for x in val:
                if x.get('meth')==meth and x['r']==r: g[x['k']].append(x[key] is not None)
            ks=sorted(g); a.plot([k-r for k in ks],[np.mean(g[k]) for k in ks],sty,label=name,ms=4)
        a.set_ylim(-0.03,1.03); a.set_xticks([0,1,2,4,r] if r>4 else [0,1,2,4]); a.set_xticklabels(['$r$','$r{+}1$','$r{+}2$','$r{+}4$','$2r$'] if r>4 else ['$r$','$r{+}1$','$r{+}2$','$r{+}4{=}2r$'])
        if row==0: a.set_title(f'$r={r}$, $n=24$')
        if row==1: a.set_xlabel('width $k$')
    ax[row][0].set_ylabel(lab+'\nsuccess fraction')
h,l=ax[0][1].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=4,fontsize=7,frameon=False)
plt.tight_layout(rect=(0,0.06,1,1)); plt.savefig(O+'width_sweep.pdf'); plt.close()
c=[x for x in rate if x.get('conv')]
fig,ax=plt.subplots(1,2,figsize=(7,2.7))
ax[0].plot([x['theory_rate'] for x in c],[x['emp_rate'] for x in c],'o',ms=3); ax[0].plot([0.65,1],[0.65,1],'k-',lw=.5)
ax[0].set_xlabel(r'predicted $\max_{\lambda>0}|1-w\lambda|$'); ax[0].set_ylabel('observed linear rate'); ax[0].set_title('raw relaxed ALS, $w=1/2$')
a=[x for x in n125 if x['task']=='N1' and x.get('conv')]
lk=[x['lmax'] for x in a if x['k']==x['r']]; lo=[x['lmax'] for x in a if x['k']>x['r']]
ax[1].hist(lk,bins=12,label='$k=r$'); ax[1].axvline(3,color='C1',lw=2,label=f'$k>r$ (all {len(lo)} at 3)')
ax[1].set_xlabel(r'$\lambda_{\max}(M^*M|_Q)$'); ax[1].set_ylabel('count'); ax[1].legend(fontsize=7); ax[1].set_title('linear threshold $2/\\lambda_{\\max}$')
plt.tight_layout(); plt.savefig(O+'rate_window.pdf'); plt.close()
print('ok')
