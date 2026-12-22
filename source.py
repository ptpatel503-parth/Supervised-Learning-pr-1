from IPython.display import display
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from time import perf_counter
import json
rng = np.random.default_rng(42)
out = Path('outputs'); out.mkdir(exist_ok=True)
N = 600
area = rng.uniform(650, 3500, N)
bed = rng.integers(1, 6, N)
bath = rng.integers(1, 4, N)
location = rng.uniform(1, 10, N)
age = rng.uniform(0, 45, N)
price = (30000 + 125*area + 8500*bed + 11000*bath
         + 9000*location - 850*age + 0.009*(area-1800)**2
         + rng.normal(0, 18000, N))
df = pd.DataFrame({'House Area (sq.ft)':area, 'Bedrooms':bed,
    'Bathrooms':bath, 'Location Score':location, 'Age of Property':age,
    'House Price':price})
df.to_csv('house_prices.csv', index=False)
display(df.head(), df.describe().round(2))
print('Missing values:', df.isna().sum().sum())

features = list(df.columns[:-1]); target = 'House Price'
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, f in zip(axes.flat, features):
    ax.scatter(df[f], df[target], alpha=.35, s=12)
    ax.set(xlabel=f, ylabel='House Price (CU)')
axes.flat[-1].axis('off')
fig.suptitle('Features versus house price — synthetic data')
fig.tight_layout(); fig.savefig(out/'feature_relationships.png', dpi=150); plt.show()

X = df[features]; y = df[target]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42)
print('Training:', len(Xtr), 'Testing:', len(Xte))

a = [features[0]]
models = {
 'Simple linear': (LinearRegression(), a),
 'Multiple linear': (LinearRegression(), features),
 'Polynomial degree 2': (make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression()), a)
}
def metrics(actual, pred, p):
    n = len(actual)
    mse = mean_squared_error(actual, pred)
    r2 = r2_score(actual, pred)
    return {'MSE':mse, 'MAE':mean_absolute_error(actual,pred),
            'RMSE':np.sqrt(mse), 'R2':r2,
            'Adjusted R2':1-(1-r2)*(n-1)/(n-p-1)}
rows = []; predictions = {}; fitted = {}
for name,(model,cols) in models.items():
    model.fit(Xtr[cols], ytr)
    pred = model.predict(Xte[cols]); predictions[name] = pred; fitted[name] = model
    p = 2 if name == 'Polynomial degree 2' else len(cols)
    rows.append({'Model':name, **metrics(yte,pred,p),
                 'Train RMSE':np.sqrt(mean_squared_error(ytr,model.predict(Xtr[cols])))})
results = pd.DataFrame(rows).set_index('Model')
display(results.round(3))
results.to_csv(out/'model_metrics.csv')

simple = fitted['Simple linear']
print('Intercept:', simple.intercept_, 'Slope per sq.ft:', simple.coef_[0])
xx = pd.DataFrame({a[0]:np.linspace(Xtr[a[0]].min(),Xtr[a[0]].max(),200)})
fig, ax = plt.subplots(figsize=(8,5))
ax.scatter(Xte[a[0]],yte,alpha=.4,label='Test observations')
for name in ['Simple linear','Polynomial degree 2']:
    ax.plot(xx[a[0]],fitted[name].predict(xx),label=name)
ax.set(xlabel='Area (sq.ft)',ylabel='Price (CU)',title='Linear vs polynomial fit (trained on training set)')
ax.legend(); fig.tight_layout(); fig.savefig(out/'regression_curves.png',dpi=150); plt.show()

res = yte.to_numpy() - predictions['Multiple linear']
fig, ax = plt.subplots(figsize=(7,4))
ax.scatter(predictions['Multiple linear'],res,alpha=.5)
ax.axhline(0,linestyle='--'); ax.set(xlabel='Predicted price (CU)',ylabel='Residual (actual − predicted)',title='Multiple regression: residual diagnostic')
fig.tight_layout(); fig.savefig(out/'residuals.png',dpi=150); plt.show()
print('Residual mean:',res.mean().round(2),'Residual SD:',res.std().round(2))

scaler = StandardScaler().fit(Xtr)
Z = np.column_stack([np.ones(len(Xtr)),scaler.transform(Xtr)])
ym, ys = ytr.mean(), ytr.std(ddof=0)
t = (ytr.to_numpy()-ym)/ys
def gradient_descent(Z,t,batch_size,epochs=150,lr=.03,seed=42):
    rng = np.random.default_rng(seed)
    w = np.zeros(Z.shape[1]); history=[]
    start = perf_counter()
    for epoch in range(epochs):
        order = rng.permutation(len(t))
        rate = lr/(1+epoch/40)
        for i in range(0,len(t),batch_size):
            ix = order[i:i+batch_size]
            zb, tb = Z[ix], t[ix]
            w -= rate * (2/len(ix)) * (zb.T @ (zb @ w-tb))
        history.append(np.mean((Z@w-t)**2))
    return w,np.array(history),perf_counter()-start
gdrows=[]; histories={}
Zte=np.column_stack([np.ones(len(Xte)),scaler.transform(Xte)])
for name,b in [('Batch',len(t)),('SGD',1),('Mini-batch',32)]:
    w,h,seconds=gradient_descent(Z,t,b)
    histories[name]=h
    pred=(Zte@w)*ys+ym
    gdrows.append({'Method':name,'Seconds':seconds,'Final train scaled MSE':h[-1],
                   'Test RMSE':np.sqrt(mean_squared_error(yte,pred))})
gdresults=pd.DataFrame(gdrows).set_index('Method')
display(gdresults.round(4)); gdresults.to_csv(out/'gradient_descent.csv')
fig,ax=plt.subplots(figsize=(8,4))
for name,h in histories.items(): ax.plot(np.arange(1,len(h)+1),h,label=name)
ax.set(xlabel='Epoch',ylabel='Scaled training MSE',title='Gradient descent convergence')
ax.legend(); fig.tight_layout(); fig.savefig(out/'gradient_descent.png',dpi=150); plt.show()

cv = KFold(n_splits=5,shuffle=True,random_state=42)
cvrows=[]
for name,(model,cols) in models.items():
    scores = np.sqrt(-cross_val_score(model,Xtr[cols],ytr,cv=cv,
                                      scoring='neg_mean_squared_error'))
    cvrows.append({'Model':name,'CV mean RMSE':scores.mean(),'CV SD RMSE':scores.std(ddof=1)})
cvresults=pd.DataFrame(cvrows).set_index('Model')
display(cvresults.round(2)); cvresults.to_csv(out/'cross_validation.csv')
fig,ax=plt.subplots(figsize=(8,4))
results[['Train RMSE','RMSE']].rename(columns={'RMSE':'Test RMSE'}).plot.bar(ax=ax)
ax.set(ylabel='RMSE (CU)',title='Training vs test error'); ax.tick_params(axis='x',rotation=15)
fig.tight_layout(); fig.savefig(out/'model_comparison.png',dpi=150); plt.show()

best = cvresults['CV mean RMSE'].idxmin()
print('Selected by lowest mean training-CV RMSE:',best)
print('Held-out test results for selected model:')
display(results.loc[[best]].round(3))
summary = {'selected':best,'metrics':results.reset_index().to_dict(orient='records'),
           'cv':cvresults.reset_index().to_dict(orient='records'),
           'gd':gdresults.reset_index().to_dict(orient='records')}
(out/'summary.json').write_text(json.dumps(summary,indent=2))