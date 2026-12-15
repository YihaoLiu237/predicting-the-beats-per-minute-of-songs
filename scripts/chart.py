"""Build the model comparison from the archived validation tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root/'results'
cv = pd.read_csv(results/'cv_results.csv').iloc[:5]
n = cv.validation_n
def pooled(x):
    return np.sqrt(np.average(np.asarray(x)**2,weights=n))

features = pd.read_csv(results/'feature_results.csv').set_index('group')
res = pd.read_csv(results/'residual_results.csv').set_index('model')
scores = {'Training mean':pooled(cv.mean_rmse), 'Ridge':pooled(cv.ridge_rmse),
          'Histogram boosting':pooled(cv.hist_rmse),
          '+ Frequency encoding':pooled(features.loc['frequency','fold1':'fold5'])}
for key,label in [('v2','Weighted ensemble  /  v2'),('v3','Regularized LightGBM  /  v3'),('v3_tree','Residual correction')]:
    scores[label]=res.loc[key,'overall_oof']
fig,ax=plt.subplots(figsize=(10,5))
fig.subplots_adjust(left=.31,right=.84,top=.76,bottom=.13)
fig.text(.04,.9,'How much does each model improve on the mean?',fontsize=18,weight='bold',color='#122f42')
fig.text(.04,.82,'BPM reduction in pooled RMSE   /   524,164 held-out predictions   /   5 folds, seed 42',fontsize=11,color='#486274')
fig.text(.87,.78,'OOF RMSE',weight='bold',color='#122f42')
for i,(label,score) in enumerate(scores.items()):
    gain=scores['Training mean']-score
    color='#00796f' if i==6 else '#437498'
    ax.barh(i,gain,height=.48,color=color)
    ax.plot(gain,i,'o',color=color,ms=5,clip_on=False)
    ax.text(1.05,i,f'{score:.6f}',transform=ax.get_yaxis_transform(),va='center',color=color,weight='bold')
    print(label,score)
ax.set_yticks(range(len(scores)),scores)
ax.set_xlim(0,.012)
ax.invert_yaxis()
ax.set_axisbelow(True)
ax.grid(axis='x',color='#e1eaf0')
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=9,colors='#223f51')
fig.savefig(root/'docs/model_progress.png',dpi=160)
