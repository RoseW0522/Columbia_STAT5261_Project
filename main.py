import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import stats, optimize, linalg, cluster
from scipy.special import logsumexp
import statsmodels.api as sm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

ASSETS = ['XLK', 'XLF', 'XLE', 'XLV', 'XLY', 'XLP', 'XLI', 'XLU', 'XLB', 'XLRE']
MARKET = 'SPY'
TICKERS = ASSETS + [MARKET]
START, END = '2016-11-01', '2026-12-01'  # end exclusive; Nov 2016 price is the base
RF, CAPITAL, SEED = .00375, 100_000., 5261
EPS = 1e-12


def save(df, path, index=True):
    df.to_csv(path, index=index, float_format='%.10g')


def figure(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / (name + '.png'), dpi=180, bbox_inches='tight')
    plt.close(fig)


def load_data(args, data):
    """One common, uninterrupted monthly panel. Never fill missing months."""
    if args.demo:
        rng = np.random.default_rng(SEED)
        n = 120
        market = rng.standard_t(6, n) * .033 + .009
        energy = rng.normal(0, .045, n)
        beta = np.array([1.3, 1.2, 1.1, .75, 1.2, .55, 1.1, .45, 1., .75])
        r = market[:, None] * beta + rng.normal(0, .024, (n, 10))
        r[:, 2] += energy
        r += np.linspace(.002, -.001, 10)
        vals = np.vstack([np.zeros(11), np.column_stack([r, market])])
        prices = pd.DataFrame(100 * np.exp(vals.cumsum(axis=0)),
                              index=pd.period_range('2016-11', '2026-11', freq='M').to_timestamp('M'),
                              columns=TICKERS)
    elif args.prices:
        prices = pd.read_csv(args.prices, index_col=0, parse_dates=True)
    else:
        import yfinance as yf
        raw = yf.download(TICKERS, start=START, end=END, interval='1d',
                          auto_adjust=False, progress=False, threads=True)
        if raw.empty or 'Adj Close' not in raw.columns.get_level_values(0):
            raise RuntimeError('Yahoo download returned no adjusted prices; retry or use --prices.')
        prices = raw['Adj Close'].copy()
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None)
    prices = prices.sort_index()
    if prices.index.has_duplicates:
        raise ValueError('Duplicate price dates found.')
    if not set(TICKERS).issubset(prices.columns):
        raise ValueError(f'Missing tickers: {set(TICKERS) - set(prices.columns)}')
    prices = prices[TICKERS].apply(pd.to_numeric, errors='coerce')
    # Monthly last observed adjusted close; retain calendar-month labels.
    prices = prices.groupby(prices.index.to_period('M')).last()
    expected = pd.period_range('2016-11', '2026-11', freq='M')
    prices = prices.reindex(expected)
    if prices.isna().any().any() or (prices <= 0).any().any():
        missing = prices.isna().sum().to_dict()
        raise ValueError(f'Incomplete or nonpositive common price panel: {missing}. Do not interpolate.')
    prices.index = prices.index.to_timestamp('M')
    prices.index.name = 'Date'
    returns = np.log(prices).diff().iloc[1:]
    assert len(returns) == 120 and np.isfinite(returns).all().all()
    save(prices, data / 'monthly_adjusted_prices.csv')
    save(returns, data / 'monthly_log_returns.csv')
    save(np.expm1(returns), data / 'monthly_simple_returns.csv')
    return prices, returns


# RQ1: marginal distributions and descriptive statistics

def fit_marginals(r, tables, figs):
    fits, rows = {}, []
    hist, axes = plt.subplots(5, 2, figsize=(11, 15))
    qq, qaxes = plt.subplots(5, 2, figsize=(11, 15))
    for j, name in enumerate(r.columns):
        x = r[name].to_numpy()
        n = len(x)
        loc, scale = stats.norm.fit(x)
        normal = stats.norm(loc=loc, scale=scale)
        # Standardize during MLE; df > 2 guarantees finite log-return variance.
        z = (x - loc) / scale
        def nll(p):
            a, log_s, df = p
            return -stats.t.logpdf(z, df, loc=a, scale=np.exp(log_s)).sum()
        candidates = [optimize.minimize(nll, [0., -.1, df], method='L-BFGS-B',
                      bounds=[(-5, 5), (-8, 4), (2.05, 200)]) for df in (4., 10., 40.)]
        good = [a for a in candidates if a.success and np.isfinite(a.fun)]
        if not good:
            raise RuntimeError(f'Student-t marginal fit failed for {name}')
        a, log_s, df = min(good, key=lambda p:p.fun).x
        tloc, tscale = loc + scale*a, scale*np.exp(log_s)
        student = stats.t(df, loc=tloc, scale=tscale)
        ln, lt = normal.logpdf(x).sum(), student.logpdf(x).sum()
        an, at = 4-2*ln, 6-2*lt
        bn, bt = 2*np.log(n)-2*ln, 3*np.log(n)-2*lt
        best = 'Student-t' if at < an else 'Normal'
        fits[name] = {'Normal': normal, 'Student-t': student, 'Best': student if best=='Student-t' else normal}
        jb = stats.jarque_bera(x)
        rows.append(dict(asset=name, mean=x.mean(), volatility=x.std(ddof=1),
                         skewness=stats.skew(x, bias=False), kurtosis=stats.kurtosis(x, fisher=False, bias=False),
                         excess_kurtosis=stats.kurtosis(x, fisher=True, bias=False), min=x.min(), max=x.max(),
                         JB_stat=jb.statistic, JB_p=jb.pvalue, normal_AIC=an, t_AIC=at, normal_BIC=bn, t_BIC=bt,
                         selected=best, normal_loc=loc, normal_scale=scale, t_loc=tloc, t_scale=tscale, t_df=df,
                         t_df_at_bound=(df<2.06 or df>199.9)))
        grid = np.linspace(x.min(), x.max(), 300)
        ax = axes.flat[j]
        ax.hist(x, bins='auto', density=True, alpha=.45, label='Historical')
        ax.plot(grid, normal.pdf(grid), label='Normal')
        ax.plot(grid, student.pdf(grid), '--', label='Student-t')
        ax.set(title=name, xlabel='Monthly log return', ylabel='Density')
        if j==0: ax.legend(fontsize=8)
        stats.probplot(x, dist='norm', plot=qaxes.flat[j])
        qaxes.flat[j].set_title(name + ' normal Q-Q')
    summary = pd.DataFrame(rows).set_index('asset')
    save(summary, tables/'rq1_return_statistics_and_marginals.csv')
    figure(hist, figs, 'rq1_histograms'); figure(qq, figs, 'rq1_normal_qq')
    ax = r.plot(figsize=(12, 5), alpha=.7, linewidth=.9)
    ax.set(title='Monthly log returns', ylabel='Return'); ax.legend(ncol=5, fontsize=8)
    figure(ax.figure, figs, 'rq1_return_time_series')
    return fits, summary


# RQ2: mean-variance optimization (risky covariance; cash variance = 0)

def optimize_weights(mu, cov, target=None, cash=False, short=False):
    mu, cov = np.asarray(mu), np.asarray(cov)
    d = len(mu)
    m = np.r_[mu, RF] if cash else mu
    c = np.zeros((len(m), len(m))); c[:d, :d] = cov
    a = np.ones((1, len(m))); b = np.array([1.])
    if target is not None:
        a = np.vstack([a, 100*m]); b = np.r_[b, 100*target]
    if short:
        start = np.linalg.lstsq(a, b, rcond=None)[0]
        bounds = None
    else:
        lp = optimize.linprog(np.zeros(len(m)), A_eq=a, b_eq=b, bounds=(0, 1), method='highs')
        if not lp.success:
            raise ValueError('Infeasible long-only target return.')
        start = lp.x; bounds = [(0., 1.)]*len(m)
    scale = 1e4
    sol = optimize.minimize(lambda w: scale*w@c@w, start, jac=lambda w:2*scale*c@w,
                            method='SLSQP', bounds=bounds,
                            constraints=[{'type':'eq','fun':lambda w:a@w-b,'jac':lambda w:a}],
                            options={'ftol':1e-12,'maxiter':1500})
    if not sol.success or np.max(np.abs(a@sol.x-b))>1e-7 or (not short and sol.x.min() < -1e-8):
        raise RuntimeError(f'Portfolio optimization failed: {sol.message}')
    return sol.x if cash else np.r_[sol.x, 0.]


def portfolio_metrics(w, mu, cov):
    ret = w[:-1]@mu + w[-1]*RF
    vol = np.sqrt(max(0., w[:-1]@cov@w[:-1]))
    return dict(expected_monthly_return=ret, monthly_volatility=vol,
                monthly_sharpe=(ret-RF)/vol if vol>1e-12 else np.nan,
                annualized_sharpe=np.sqrt(12)*(ret-RF)/vol if vol>1e-12 else np.nan,
                gross_risky_exposure=np.abs(w[:-1]).sum(), gross_total_exposure=np.abs(w).sum(),
                cash_weight=w[-1], net_risky_exposure=w[:-1].sum())


def build_portfolios(r, args, tables, figs):
    mu, cov = r.mean().to_numpy(), r.cov().to_numpy()
    save(r.cov(), tables/'rq2_covariance.csv')
    d = len(mu)
    if np.linalg.eigvalsh(cov).min() <= 0:
        raise ValueError('Sample covariance is not positive definite.')
    w = {'P0_equal_weight':np.r_[np.ones(d)/d, 0.],
         'P1_GMV_short':optimize_weights(mu,cov,short=True),
         'P2_GMV_long':optimize_weights(mu,cov)}
    # One common target on the efficient risky-only branch for BOTH constraints.
    lower = max(RF, mu.min(), *(w[k][:-1]@mu for k in ('P1_GMV_short','P2_GMV_long')))
    upper = mu.max()
    if upper-lower <= 1e-8:
        raise ValueError('No common target strictly above cash and both GMVs and below max risky mean.')
    target = args.target if args.target is not None else (.008 if lower < .008 < upper else (lower+upper)/2)
    if not lower < target < upper:
        raise ValueError(f'Target must lie strictly inside ({lower:.6f}, {upper:.6f}).')
    for key, cash, short in [('P3_target_risky_short',False,True),('P4_target_risky_long',False,False),
                             ('P5_target_cash_short',True,True),('P6_target_cash_long',True,False)]:
        w[key] = optimize_weights(mu,cov,target,cash,short)
    weights = pd.DataFrame(w,index=list(r.columns)+['Risk_free'])
    metrics = pd.DataFrame({k:portfolio_metrics(v,mu,cov) for k,v in w.items()}).T
    save(weights,tables/'rq2_portfolio_weights.csv'); save(weights*CAPITAL,tables/'rq2_dollar_allocations.csv')
    save(metrics,tables/'rq2_portfolio_metrics.csv')
    keys=list(w); comparisons=[]
    for i,j in [(1,2),(3,4),(5,6),(3,5),(4,6)]+[(0,j) for j in range(1,7)]:
        diff=metrics.loc[keys[j]]-metrics.loc[keys[i]]
        comparisons.append(dict(reference=keys[i],comparison=keys[j],**diff.to_dict()))
    save(pd.DataFrame(comparisons),tables/'rq2_portfolio_pairwise_differences.csv',False)
    ax=weights.T.plot.bar(figsize=(12,6)); ax.set(ylabel='Weight',title='Portfolio allocations'); ax.legend(ncol=4,fontsize=8)
    figure(ax.figure,figs,'rq2_weights')
    fig,ax=plt.subplots(figsize=(9,6)); frontier=[]
    for cash in (False,True):
        for short in (False,True):
            label=('Risky + cash' if cash else 'Risky only')+(' / short allowed' if short else ' / long only')
            lo=RF if cash else w['P1_GMV_short' if short else 'P2_GMV_long'][:-1]@mu
            for t in np.linspace(lo,upper,45):
                ww=optimize_weights(mu,cov,t,cash,short)
                met=portfolio_metrics(ww,mu,cov)
                frontier.append(dict(model=label,**met))
            sub=[x for x in frontier if x['model']==label]
            ax.plot([x['monthly_volatility'] for x in sub],[x['expected_monthly_return'] for x in sub],label=label)
    # Unrestricted tangency direction and long-only maximum Sharpe risky portfolio.
    direction=linalg.solve(cov,mu-RF,assume_a='pos')
    tangencies={}
    if direction.sum()>0:
        tangencies['short_allowed']=np.r_[direction/direction.sum(),0.]
    def neg_sharpe(v): return -(v@(mu-RF))/np.sqrt(v@cov@v)
    tan=optimize.minimize(neg_sharpe,np.ones(d)/d,method='SLSQP',bounds=[(0,1)]*d,
                          constraints=[{'type':'eq','fun':lambda v:v.sum()-1}],options={'ftol':1e-12,'maxiter':1000})
    if tan.success and abs(tan.x.sum()-1)<1e-7:
        tangencies['long_only']=np.r_[tan.x,0.]
    if tangencies:
        save(pd.DataFrame(tangencies,index=weights.index),tables/'rq2_tangency_weights.csv')
        for k,v in tangencies.items():
            mm=portfolio_metrics(v,mu,cov)
            ax.scatter(mm['monthly_volatility'],mm['expected_monthly_return'],marker='*',s=110,label='Tangency '+k)
    for k,row in metrics.iterrows():
        ax.scatter(row.monthly_volatility,row.expected_monthly_return,s=25)
        ax.annotate(k.split('_')[0],(row.monthly_volatility,row.expected_monthly_return),fontsize=8,xytext=(4,4),textcoords='offset points')
    ax.set(xlabel='Monthly volatility',ylabel='Expected monthly log return',title='Efficient frontiers'); ax.legend(fontsize=8)
    figure(fig,figs,'rq2_efficient_frontiers'); save(pd.DataFrame(frontier),tables/'rq2_efficient_frontier_points.csv',False)
    return weights,metrics,target


# RQ3: CAPM

def capm(r, market, weights, metrics, tables, figs):
    rows=[]
    x=sm.add_constant((market-RF).to_numpy())
    for name in r.columns:
        y=(r[name]-RF).to_numpy(); fit=sm.OLS(y,x).fit(cov_type='HC3')
        ci=fit.conf_int()[1]
        rows.append(dict(asset=name,alpha=fit.params[0],beta=fit.params[1],beta_CI_low=ci[0],beta_CI_high=ci[1],
                         alpha_p=fit.pvalues[0],beta_zero_p=fit.pvalues[1],beta_one_p=float(np.asarray(fit.t_test(([0,1],1)).pvalue).item()),
                         R2=fit.rsquared,residual_volatility=np.std(fit.resid,ddof=1),
                         monthly_sharpe=(r[name].mean()-RF)/r[name].std(ddof=1)))
    out=pd.DataFrame(rows).set_index('asset'); save(out,tables/'rq3_asset_CAPM.csv')
    result=metrics.copy(); result['portfolio_beta']=weights.loc[r.columns].T@out.beta
    result['portfolio_alpha']=weights.loc[r.columns].T@out.alpha
    save(result,tables/'rq3_portfolio_performance.csv')
    fig,ax=plt.subplots(figsize=(9,4)); ax.errorbar(out.index,out.beta,yerr=[out.beta-out.beta_CI_low,out.beta_CI_high-out.beta],fmt='o',capsize=4)
    ax.axhline(1,linestyle='--',color='gray'); ax.set(title='CAPM beta (HC3 95% confidence intervals)',ylabel='Beta')
    figure(fig,figs,'rq3_CAPM_beta'); return out,result


# RQ4: multivariate copulas. Rank pseudo-observations; no pairwise stitching.

def pobs(x):
    x=np.asarray(x); return np.column_stack([stats.rankdata(x[:,j])/(len(x)+1) for j in range(x.shape[1])])


def pd_corr(r):
    r=(r+r.T)/2; e,v=np.linalg.eigh(r); r=(v*np.maximum(e,1e-6))@v.T
    s=np.sqrt(np.diag(r)); return r/np.outer(s,s)


def gaussian_logpdf(u,r):
    z=stats.norm.ppf(u); L=np.linalg.cholesky(r)
    y=linalg.solve_triangular(L,z.T,lower=True).T
    return -np.log(np.diag(L)).sum()-.5*(np.sum(y*y,axis=1)-np.sum(z*z,axis=1))


def fit_gaussian(u):
    z=stats.norm.ppf(u); n,d=z.shape; s=z.T@z/n; ii=np.tril_indices(d,-1)
    L=np.linalg.cholesky(pd_corr(np.corrcoef(z,rowvar=False))); L=L/np.diag(L)[:,None]
    def unpack(p):
        a=np.eye(d); a[ii]=p; norms=np.linalg.norm(a,axis=1,keepdims=True); b=a/norms
        return b@b.T,b,norms
    def obj(p):
        r,b,norms=unpack(p)
        try: inv=linalg.solve(r,np.eye(d),assume_a='pos')
        except (ValueError,np.linalg.LinAlgError): return 1e100,np.zeros_like(p)
        f=n/2*(np.linalg.slogdet(r)[1]+np.trace(inv@s)-np.trace(s))
        g=n/2*(inv-inv@s@inv); gb=2*g@b
        ga=(gb-(gb*b).sum(axis=1,keepdims=True)*b)/norms
        return f,ga[ii]
    fit=optimize.minimize(obj,L[ii],jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-11,'gtol':1e-7})
    if not fit.success:
        warnings.warn('Gaussian MPL optimizer did not converge; using initial normal-score correlation.'); return pd_corr(np.corrcoef(z,rowvar=False)),False
    return unpack(fit.x)[0],True


def eulerian(n):
    a=np.array([1.])
    for m in range(2,n+1):
        b=np.zeros(m)
        for k in range(m):
            if k<len(a): b[k]+=(k+1)*a[k]
            if k>0: b[k]+=(m-k)*a[k-1]
        a=b
    return a


def arch_logpdf(u,family,theta):
    d=u.shape[1]; lu=np.log(u)
    if (family=='Gumbel' and theta==1) or (family!='Gumbel' and theta==0): return np.zeros(len(u))
    if family=='Clayton':
        log_s=np.log1p(np.expm1(-theta*lu).sum(axis=1))
        return np.log1p(theta*np.arange(d)).sum()-(1+theta)*lu.sum(axis=1)-(d+1/theta)*log_s
    if family=='Frank':
        # Li_{1-d}(q)=q*A_{d-1}(q)/(1-q)^d, using Eulerian polynomial.
        p=-np.expm1(-theta); logq=np.log(-np.expm1(-theta*u)).sum(axis=1)-(d-1)*np.log(p)
        logq=np.minimum(logq,-np.finfo(float).eps); q=np.exp(logq)
        poly=np.polynomial.polynomial.polyval(q,eulerian(d-1))
        log_li=logq+np.log(poly)-d*np.log(-np.expm1(logq))
        log_jac=d*np.log(theta)-np.log(np.expm1(theta*u)).sum(axis=1)
        return log_li-np.log(theta)+log_jac
    if family=='Gumbel':
        alpha=1/theta; lnu=np.log(-lu); lt=logsumexp(theta*lnu,axis=1); lx=alpha*lt
        # (-1)^d psi^(d)(t) = exp(-t^alpha) t^-d P_d(t^alpha).
        a=np.array([1.])
        for k in range(d):
            b=np.zeros(len(a)+1); b[:-1]+=(k-alpha*np.arange(len(a)))*a; b[1:]+=alpha*a; a=b
        pos=a>0
        lp=logsumexp(np.log(a[pos])[None,:]+lx[:,None]*np.arange(len(a))[pos],axis=1)
        return -np.exp(lx)-d*lt+lp+d*np.log(theta)+(theta-1)*lnu.sum(axis=1)-lu.sum(axis=1)
    raise ValueError(family)


def t_logpdf(u,r,df):
    z=stats.t.ppf(u,df)
    return stats.multivariate_t.logpdf(z,shape=r,df=df)-stats.t.logpdf(z,df).sum(axis=1)


def fit_copulas(r,tables,figs,include_t=True):
    for method in ['pearson','spearman','kendall']:
        corr=r.corr(method=method); save(corr,tables/f'rq4_{method}_correlation.csv')
        fig,ax=plt.subplots(figsize=(8,7)); sns.heatmap(corr,vmin=-1,vmax=1,center=0,cmap='vlag',annot=True,fmt='.2f',ax=ax)
        ax.set_title(method.title()+' correlation'); figure(fig,figs,'rq4_'+method+'_heatmap')
    u=pobs(r); d=u.shape[1]; n=len(u); models={}; rows=[]
    def add(name,model,ll,k,method,converged=True,boundary=False,lower=0.,upper=0.):
        models[name]=model
        rows.append(dict(copula=name,method=method,theta=model.get('theta',np.nan),df=model.get('df',np.nan),
                         parameters=k,log_pseudolikelihood=ll,pseudo_AIC=2*k-2*ll,pseudo_BIC=np.log(n)*k-2*ll,
                         converged=converged,at_parameter_boundary=boundary,lower_tail_dependence=lower,upper_tail_dependence=upper))
    R,ok=fit_gaussian(u); k=d*(d-1)//2
    add('Gaussian',{'R':R},gaussian_logpdf(u,R).sum(),k,'maximum pseudo-likelihood' if ok else 'normal-score correlation fallback',ok)
    save(pd.DataFrame(R,index=r.columns,columns=r.columns),tables/'rq4_gaussian_copula_correlation.csv')
    for name,lo,hi,ind in [('Clayton',.0001,40.,0.),('Frank',.001,25.,0.),('Gumbel',1.000001,30.,1.)]:
        sol=optimize.minimize_scalar(lambda x:-arch_logpdf(u,name,x).sum(),bounds=(lo,hi),method='bounded',options={'xatol':1e-8})
        if not sol.success or not np.isfinite(sol.fun): raise RuntimeError(f'{name} copula fit failed')
        theta=float(sol.x) if sol.fun<0 else ind
        ll=float(-sol.fun) if sol.fun<0 else 0.
        lower=2**(-1/theta) if name=='Clayton' and theta>0 else 0.
        upper=2-2**(1/theta) if name=='Gumbel' else 0.
        add(name,{'theta':theta},ll,1,'maximum pseudo-likelihood (exchangeable)',boundary=theta==ind or theta>hi-.001,lower=lower,upper=upper)
    if include_t:
        # Optional Student-t copula: Kendall-tau correlation estimate, then fit df by pseudo-likelihood.
        T=pd_corr(np.sin(np.pi/2*r.corr(method='kendall').to_numpy()))
        sol=optimize.minimize_scalar(lambda df:-t_logpdf(u,T,df).sum(),bounds=(2.05,100),method='bounded')
        if not sol.success: raise RuntimeError('Student-t copula df fit failed')
        df=float(sol.x); tc=np.clip(T,-1+EPS,1.); lam=2*stats.t.cdf(-np.sqrt((df+1)*(1-tc)/(1+tc)),df+1)
        np.fill_diagonal(lam,1.)
        add('Student-t',{'R':T,'df':df},-sol.fun,k+1,'Kendall tau + conditional df pseudo-likelihood',boundary=df<2.06 or df>99.9,
            lower=lam[np.triu_indices(d,1)].mean(),upper=lam[np.triu_indices(d,1)].mean())
        save(pd.DataFrame(T,index=r.columns,columns=r.columns),tables/'rq4_student_t_copula_correlation.csv')
        save(pd.DataFrame(lam,index=r.columns,columns=r.columns),tables/'rq4_student_t_pairwise_tail_dependence.csv')
    result=pd.DataFrame(rows).set_index('copula'); save(result,tables/'rq4_copula_fit.csv')
    save(pd.DataFrame(u,index=r.index,columns=r.columns),tables/'rq4_pseudo_observations.csv')
    # Empirical finite-threshold tail co-exceedance (not asymptotic tail dependence).
    tail=[]
    for j in range(d):
        for i in range(j):
            for q in [.05,.10,.20]:
                a,b=u[:,i],u[:,j]
                tail.append(dict(asset1=r.columns[i],asset2=r.columns[j],threshold=q,
                                 lower_joint=np.mean((a<q)&(b<q)),upper_joint=np.mean((a>1-q)&(b>1-q)),
                                 lower_conditional=np.sum((a<q)&(b<q))/max(1,np.sum(a<q)),
                                 upper_conditional=np.sum((a>1-q)&(b>1-q))/max(1,np.sum(a>1-q))))
    save(pd.DataFrame(tail),tables/'rq4_empirical_tail_coexceedance.csv',False)
    return models,result


def sample_copula(name,model,n,d,rng):
    if name in ('Gaussian','Student-t'):
        z=rng.standard_normal((n,d))@np.linalg.cholesky(model['R']).T
        if name=='Gaussian': u=stats.norm.cdf(z)
        else:
            df=model['df']; u=stats.t.cdf(z/np.sqrt(rng.chisquare(df,n)[:,None]/df),df)
    else:
        theta=model['theta']
        if theta==0 or (name=='Gumbel' and theta==1): return rng.uniform(EPS,1-EPS,(n,d))
        e=np.maximum(rng.exponential(size=(n,d)),np.finfo(float).tiny)
        if name=='Clayton':
            v=np.maximum(rng.gamma(1/theta,size=n),np.finfo(float).tiny)
            u=np.exp(-np.log1p(e/v[:,None])/theta)
        elif name=='Frank':
            p=-np.expm1(-theta); v=rng.logseries(p,size=n)
            u=-np.log1p(-p*np.exp(-e/v[:,None]))/theta
        elif name=='Gumbel':
            a=1/theta; angle=rng.uniform(EPS,np.pi-EPS,n); ex=np.maximum(rng.exponential(size=n),EPS)
            logv=np.log(np.sin(a*angle))-np.log(np.sin(angle))/a+(1-a)/a*(np.log(np.sin((1-a)*angle))-np.log(ex))
            u=np.exp(-np.exp(np.clip(a*(np.log(e)-logv[:,None]),-745,700)))
        else: raise ValueError(name)
    return np.clip(u,EPS,1-EPS)


# RQ5: multivariate simulation = copula U followed by inverse marginal CDFs

def joint_returns(u,fits,kind):
    return np.column_stack([fits[name][kind].ppf(u[:,j]) for j,name in enumerate(fits)])


def var_es(loss,level):
    """Primary ES follows the professor's strict exceedance rule; also report fractional-tail ES."""
    loss=np.asarray(loss); q=np.quantile(loss,level,method='linear')
    tail=loss[loss>q]
    es=tail.mean() if len(tail) else q  # degenerate/no strict exceedance convention
    s=np.sort(loss)[::-1]; count=(1-level)*len(s); k=int(np.floor(count+1e-10)); frac=max(0.,count-k)
    fractional=(s[:k].sum()+frac*s[min(k,len(s)-1)])/count
    return float(q),float(es),float(fractional),len(tail)


def risk_rows(x,weights,method,marginal):
    port=np.asarray(x)@weights.iloc[:-1].to_numpy()+RF*weights.iloc[-1].to_numpy()
    rows=[]
    for j,k in enumerate(weights.columns):
        for a in [.95,.99]:
            v,e,ef,nt=var_es(-CAPITAL*port[:,j],a)
            rows.append(dict(portfolio=k,method=method,marginals=marginal,confidence=a,VaR_USD=v,ES_USD=e,
                             ES_fractional_USD=ef,strict_tail_count=nt,n=len(port)))
    return rows


def risk_analysis(r,weights,fits,models,args,tables,figs):
    rows=risk_rows(r,weights,'Historical','Empirical'); sim={}; diag=[]
    for i,(name,model) in enumerate(models.items()):
        u=sample_copula(name,model,args.simulations,r.shape[1],np.random.default_rng(SEED+i+100))
        x=joint_returns(u,fits,'Best'); sim[name]=x
        rows+=risk_rows(x,weights,name,'Best')
        for j,asset in enumerate(r.columns):
            # Uniform marginal KS statistic as numerical simulation diagnostic, not a model fit test.
            diag.append(dict(copula=name,asset=asset,uniform_mean=u[:,j].mean(),uniform_sd=u[:,j].std(),
                             uniform_KS_stat=stats.kstest(u[:,j],'uniform').statistic))
        if name=='Gaussian':
            for kind in ['Normal','Student-t']:
                rows+=risk_rows(joint_returns(u,fits,kind),weights,name,kind)
    result=pd.DataFrame(rows); save(result,tables/'rq5_all_var_es.csv',False)
    core=result[result.marginals.isin(['Empirical','Best'])]
    save(core,tables/'rq5_copula_comparison_all_portfolios.csv',False)
    marginal=result[(result.method=='Gaussian')]; save(marginal,tables/'rq5_marginal_comparison.csv',False)
    save(pd.DataFrame(diag),tables/'rq5_simulation_uniform_diagnostics.csv',False)
    for a in [.95,.99]:
        for metric in ['VaR_USD','ES_USD']:
            p=core[core.confidence==a].pivot(index='portfolio',columns='method',values=metric)
            fig,ax=plt.subplots(figsize=(11,5)); sns.heatmap(p,annot=True,fmt='.0f',cmap='YlOrRd',ax=ax)
            ax.set_title(f'{metric} at {a:.0%} confidence (USD)'); figure(fig,figs,f'rq5_{metric}_{int(a*100)}')
    # Historical exact simple-return dollar loss sensitivity; cash uses the specified monthly simple rate.
    exact=risk_rows(np.expm1(r),weights,'Historical_exact_simple','Empirical_simple')
    save(pd.DataFrame(exact),tables/'rq5_historical_simple_return_sensitivity.csv',False)
    return core,sim


# RQ6: PCA, factor model, diversification and reduced-asset experiment

def pca_fit(r,standardize):
    center=r.mean(); scale=r.std(ddof=1) if standardize else pd.Series(1.,index=r.columns)
    z=(r-center)/scale; val,vec=np.linalg.eigh(z.cov().to_numpy()); order=np.argsort(val)[::-1]; val,vec=val[order],vec[:,order]
    # Deterministic sign convention for readability (largest absolute coefficient positive).
    for j in range(len(val)):
        if vec[np.argmax(np.abs(vec[:,j])),j]<0: vec[:,j]*=-1
    names=[f'PC{i+1}' for i in range(len(val))]; load=pd.DataFrame(vec,index=r.columns,columns=names)
    scores=pd.DataFrame(z.to_numpy()@vec,index=r.index,columns=names)
    exp=pd.DataFrame({'eigenvalue':val,'explained_variance':val/val.sum(),'cumulative_variance':np.cumsum(val)/val.sum()},index=names)
    return exp,load,scores


def pca_analysis(r,market,weights,capm_out,target,sim,copula_fit,tables,figs):
    pcas={}; thresholds=[]
    for mode in ['covariance','correlation']:
        exp,load,scores=pca_fit(r,mode=='correlation'); pcas[mode]=(exp,load,scores)
        for a in [.70,.80,.90]: thresholds.append(dict(PCA=mode,threshold=a,number_of_PCs=int(np.searchsorted(exp.cumulative_variance,a)+1)))
        save(exp,tables/f'rq6_{mode}_explained_variance.csv'); save(load,tables/f'rq6_{mode}_eigenvector_loadings.csv')
        # Correlation loadings show actual asset-PC correlation (distinct from eigenvectors).
        corr=pd.DataFrame([[r[a].corr(scores[b]) for b in scores] for a in r],index=r.columns,columns=scores.columns)
        save(corr,tables/f'rq6_{mode}_asset_PC_correlations.csv')
        save(pd.DataFrame({'SPY_correlation':scores.apply(lambda v:v.corr(market))}),tables/f'rq6_{mode}_PC_market_correlation.csv')
        fig,ax=plt.subplots(figsize=(8,4)); ax.bar(exp.index,exp.explained_variance,label='Individual'); ax.plot(exp.index,exp.cumulative_variance,'o-',label='Cumulative')
        for a in [.7,.8,.9]: ax.axhline(a,ls='--',linewidth=.7,color='gray')
        ax.set(title=mode.title()+' PCA',ylabel='Proportion of variance',ylim=(0,1.05)); ax.legend(); figure(fig,figs,f'rq6_{mode}_scree')
        fig,ax=plt.subplots(figsize=(8,5)); sns.heatmap(corr.iloc[:,:min(5,len(corr))],annot=True,fmt='.2f',vmin=-1,vmax=1,cmap='vlag',ax=ax)
        ax.set_title(mode.title()+' PCA: asset-PC correlations'); figure(fig,figs,f'rq6_{mode}_loadings')
    save(pd.DataFrame(thresholds),tables/'rq6_PCs_required.csv',False)
    exp,load,scores=pcas['covariance']; K=int(np.searchsorted(exp.cumulative_variance,.8)+1)
    rows=[]; X=sm.add_constant(scores.iloc[:,:K].to_numpy())
    for name in r:
        fit=sm.OLS((r[name]-RF).to_numpy(),X).fit()
        row=dict(asset=name,CAPM_R2=capm_out.loc[name,'R2'],PCA_factor_R2=fit.rsquared,residual_volatility=np.std(fit.resid,ddof=1),intercept=fit.params[0],K=K)
        row.update({f'beta_PC{i+1}':fit.params[i+1] for i in range(K)}); rows.append(row)
    save(pd.DataFrame(rows),tables/'rq6_PCA_factor_model.csv',False)
    exposure=weights.loc[r.columns].T@load; contribution=exposure.pow(2)*exp.eigenvalue
    save(exposure,tables/'rq6_portfolio_factor_exposures.csv'); save(contribution,tables/'rq6_portfolio_PC_variance.csv')
    save(contribution.div(contribution.sum(axis=1),axis=0),tables/'rq6_portfolio_PC_variance_shares.csv')
    # Cluster assets by standardized PCA correlation-loading vectors on first 80% PCs.
    exp_s,load_s,scores_s=pcas['correlation']; ks=int(np.searchsorted(exp_s.cumulative_variance,.8)+1)
    features=load_s.iloc[:,:ks].to_numpy()*np.sqrt(exp_s.eigenvalue.to_numpy()[:ks])
    labels=cluster.hierarchy.cut_tree(cluster.hierarchy.linkage(features,method='ward'),n_clusters=5).ravel()
    selected=[]
    for lab in np.unique(labels):
        idx=np.where(labels==lab)[0]; centroid=features[idx].mean(axis=0)
        selected.append(int(idx[np.argmin(np.linalg.norm(features[idx]-centroid,axis=1))]))
    mu=r.mean().to_numpy(); replacements=[]
    # Preserve five groups and ensure the same long-only target is feasible.
    for condition,idx in [(mu[selected].max()<target,int(mu.argmax())),(mu[selected].min()>target,int(mu.argmin()))]:
        if condition:
            old=next(j for j in selected if labels[j]==labels[idx]); selected[selected.index(old)]=idx; replacements.append((r.columns[old],r.columns[idx]))
    if not mu[selected].min()-1e-10 <= target <= mu[selected].max()+1e-10:
        raise ValueError('Reduced target remains infeasible after representative adjustments.')
    chosen=list(r.columns[selected]); sub=r[chosen]
    rw=optimize_weights(sub.mean().to_numpy(),sub.cov().to_numpy(),target=target)
    reduced=pd.Series(0.,index=weights.index); reduced.loc[chosen]=rw[:-1]; reduced.loc['Risk_free']=rw[-1]
    full=weights['P4_target_risky_long']; pair=pd.DataFrame({'Full_10':full,'Reduced_5':reduced})
    save(pair,tables/'rq6_reduced_weights.csv')
    save(pd.DataFrame({'asset':r.columns,'cluster':labels+1,'selected':[i in selected for i in range(len(r.columns))]}),tables/'rq6_asset_clusters.csv',False)
    out=pd.DataFrame({k:portfolio_metrics(v.to_numpy(),mu,r.cov().to_numpy()) for k,v in pair.items()}).T
    out['portfolio_beta']=pair.loc[r.columns].T@capm_out.beta
    # Compare both with same fitted copula; use best converged MPL among mandatory models by pseudo-AIC.
    eligible=copula_fit.loc[[k for k in ['Gaussian','Clayton','Frank','Gumbel'] if bool(copula_fit.loc[k,'converged'])]]
    best=eligible.pseudo_AIC.idxmin()
    save(out,tables/'rq6_reduced_metrics.csv')
    rr=risk_rows(r,pair,'Historical','Empirical')+risk_rows(sim[best],pair,best,'Best')
    save(pd.DataFrame(rr),tables/'rq6_reduced_risk.csv',False)
    exp_pair=pair.loc[r.columns].T@load; save(exp_pair,tables/'rq6_reduced_factor_exposures.csv')
    shares=exp_pair.pow(2)*exp.eigenvalue; save(shares.div(shares.sum(axis=1),axis=0),tables/'rq6_reduced_PC_risk_shares.csv')
    # How much variation of each original asset is explained by the five selected assets?
    design=sm.add_constant(sub.to_numpy()); recon=[]
    for name in r:
        fit=sm.OLS(r[name].to_numpy(),design).fit()
        recon.append(dict(asset=name,selected=name in chosen,R2=fit.rsquared,residual_volatility=np.std(fit.resid,ddof=1)))
    save(pd.DataFrame(recon),tables/'rq6_reconstruction_by_selected_assets.csv',False)
    return dict(factor_K=K,selected_assets=chosen,representative_replacements=replacements,reduced_risk_copula=best)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='results'); parser.add_argument('--prices',type=Path,help='CSV of daily or monthly adjusted prices (Date + all tickers)')
    parser.add_argument('--target',type=float,default=None,help='Monthly decimal target; default .008 if feasible, otherwise midpoint')
    parser.add_argument('--simulations',type=int,default=100_000); parser.add_argument('--demo',action='store_true',help='Synthetic data only; never submit demo as empirical results')
    parser.add_argument('--no-student-t-copula',action='store_true',help='Skip optional Student-t copula')
    args=parser.parse_args()
    if args.demo and args.prices: parser.error('--demo and --prices are mutually exclusive')
    if args.simulations<1000: parser.error('Use at least 1000 simulations.')
    root=Path(args.output); data=root/'data'; tables=root/'tables'; figs=root/'figures'
    for p in [data,tables,figs]: p.mkdir(parents=True,exist_ok=True)
    # Separate output directories for actual and synthetic results; prohibit mixing.
    marker=root/'data_source.json'; source='SYNTHETIC DEMO' if args.demo else ('User-provided adjusted-price CSV' if args.prices else 'Yahoo Finance adjusted close')
    if marker.exists() and json.loads(marker.read_text())['source']!=source: raise ValueError('Use a fresh output directory for a different data source.')
    marker.write_text(json.dumps({'source':source,'synthetic':args.demo},indent=2))
    _,allr=load_data(args,data); r=allr[ASSETS]; market=allr[MARKET]
    print('RQ1: distributions'); fits,summary=fit_marginals(r,tables,figs)
    print('RQ2: portfolios'); weights,metrics,target=build_portfolios(r,args,tables,figs)
    print('RQ3: CAPM'); capm_out,perf=capm(r,market,weights,metrics,tables,figs)
    print('RQ4: copulas'); models,cf=fit_copulas(r,tables,figs,not args.no_student_t_copula)
    print('RQ5: risk'); risk,sim=risk_analysis(r,weights,fits,models,args,tables,figs)
    print('RQ6: PCA and factor models'); pca_meta=pca_analysis(r,market,weights,capm_out,target,sim,cf,tables,figs)
    meta=dict(source=source,synthetic=args.demo,assets=ASSETS,market=MARKET,observations=len(r),
              first_return=str(r.index[0].date()),last_return=str(r.index[-1].date()),monthly_RF=RF,annual_RF=.045,
              capital=CAPITAL,target_monthly_return=target,seed=SEED,simulations=args.simulations,
              selected_marginals=summary.selected.to_dict(),copulas=list(models),**pca_meta)
    (root/'run_summary.json').write_text(json.dumps(meta,indent=2))
    print('\nTarget monthly return:',f'{target:.3%}'); print(perf[['expected_monthly_return','monthly_volatility','monthly_sharpe','portfolio_beta']].round(5).to_string())
    print('\nData source:',source,'\nOutputs:',root.resolve())


if __name__=='__main__':
    main()
