"""Causal choice probabilities and neural modulation of value updating."""
import numpy as np
from numba import njit
from scipy.optimize import minimize


@njit
def evaluate(theta, choices, rewards, pre, post):
    n, p = len(choices), pre.shape[1]
    probabilities, errors, rates, values = np.empty(n), np.empty(n), np.empty(n), np.empty((n,2))
    q = np.array([.5,.5])
    beta = np.exp(theta[3])
    forgetting = 1/(1+np.exp(-theta[2]))
    for t in range(n):
        values[t] = q
        logit = beta*(q[1]-q[0]) + theta[4]
        if t: logit += theta[5]*(2*choices[t-1]-1)
        for j in range(p): logit += theta[6+j]*pre[t,j]
        probabilities[t] = 1/(1+np.exp(-min(35,max(-35,logit))))
        rate_logit = theta[0] if rewards[t] else theta[1]
        for j in range(post.shape[1]): rate_logit += theta[6+p+j]*post[t,j]
        alpha = 1/(1+np.exp(-min(35,max(-35,rate_logit))))
        delta = rewards[t]-q[choices[t]]
        errors[t], rates[t] = delta, alpha
        q[choices[t]] += alpha*delta
        other = 1-choices[t]
        q[other] += forgetting*(.5-q[other])
    return probabilities, errors, rates, values


def fit(choices,rewards,pre,post,cfg,rng):
    def objective(theta):
        prob=evaluate(theta,choices,rewards,pre,post)[0]
        nll=-np.sum(choices*np.log(prob)+(1-choices)*np.log1p(-prob))
        return nll+.5*cfg.coefficient_penalty*np.sum(theta[6:]**2)
    bounds=[(-7,7),(-7,7),(-9,5),(-5,5),(-8,8),(-8,8)]+[(-5,5)]*(pre.shape[1]+post.shape[1])
    best=None
    for restart in range(cfg.restarts):
        theta=np.zeros(len(bounds))
        theta[:6]=[-1,-1,-4,1,0,1]
        if restart: theta[:6]+=rng.normal(0,1.2,6)
        result=minimize(objective,theta,method='L-BFGS-B',bounds=bounds,options={'maxiter':1500,'ftol':1e-9})
        if np.isfinite(result.fun) and (best is None or result.fun<best.fun): best=result
    if best is None: raise RuntimeError('No finite fit')
    return best


def design(table, model, train_end):
    pre_names=[] if model=='RL' else ['time','time2','time3']
    post_names=[]
    if model in ['RL_time_population','RL_time_groups','RL_time_groups_choice']:
        pre_names+=['pre_population']
    if model in ['RL_time_groups','RL_time_groups_choice']:
        pre_names+=['pre_contrast']
    if model in ['RL_time_population','RL_time_groups','RL_time_groups_update']:
        post_names+=['post_population']
    if model in ['RL_time_groups','RL_time_groups_update']:
        post_names+=['post_contrast']
    arrays=[]
    for names in [pre_names,post_names]:
        x=table[names].to_numpy(float)
        if names:
            mean=x[:train_end].mean(0); scale=x[:train_end].std(0)
            x=(x-mean)/np.where(scale>1e-9,scale,1)
        arrays.append(np.ascontiguousarray(x))
    return *arrays,pre_names,post_names
