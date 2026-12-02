"""CP322 Bank Marketing — Tanish Lad: unified evaluation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score,
    precision_score, recall_score, confusion_matrix, brier_score_loss)
from sklearn.calibration import calibration_curve

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['logistic_regression', 'neural_network', 'decision_tree']
STRATEGIES = ['baseline', 'weighted', 'smote']
METRICS = ['PR-AUC', 'ROC-AUC', 'F1', 'Precision', 'Recall', 'Brier', 'Training seconds', 'Training samples']

def evaluate(input_dir=None, output_dir=None):
    input_dir = Path(input_dir or ROOT / 'results')
    output_dir = Path(output_dir or ROOT / 'evaluation' / 'output')
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / 'data/processed/processed_arrays.npz') as data:
        y = data['y_test'].ravel()
        n_train = len(data['y_train'])
        n_smote = len(data['y_train_smote'])
    rows, curves, missing = [], [], []
    for model in MODELS:
        for strategy in STRATEGIES:
            name = f'{model}_{strategy}'
            path = input_dir / f'{name}.npz'
            if not path.exists():
                letter = dict(baseline='A', weighted='B', smote='C')[strategy]
                alias = {'logistic_regression': 'logreg', 'neural_network': 'mlp'}.get(model, model)
                path = input_dir / f'{alias}_{letter}.npz'
                if not path.exists():
                    path = input_dir / f'{model}_{letter}.npz'
            if not path.exists():
                missing.append(name)
                continue
            with np.load(path, allow_pickle=False) as run:
                p = run['y_test_prob'].ravel()
                pred = run['y_test_pred'].ravel()
                seconds = float(run['train_time_sec'].item())
                samples = int(run['n_train_samples'].item())
                params = json.loads(str(run['best_params'].item()))
                if 'y_test' in run and not np.array_equal(run['y_test'].ravel(), y):
                    raise ValueError(f'{name}: test labels do not match locked order')
            if len(p) != len(y) or not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
                raise ValueError(f'{name}: invalid probability array')
            if not np.array_equal(pred, (p >= .5).astype(int)):
                raise ValueError(f'{name}: predictions must use threshold 0.5')
            if not np.isfinite(seconds) or seconds < 0 or samples != (n_smote if strategy == 'smote' else n_train):
                raise ValueError(f'{name}: invalid training time or sample count')
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
            rows.append({'Model': model, 'Strategy': strategy,
                'PR-AUC': average_precision_score(y,p), 'ROC-AUC': roc_auc_score(y,p),
                'F1': f1_score(y,pred,zero_division=0), 'Precision': precision_score(y,pred,zero_division=0),
                'Recall': recall_score(y,pred,zero_division=0), 'Brier': brier_score_loss(y,p),
                'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp, 'Calls': tp+fp,
                'Training seconds': seconds, 'Training samples': samples,
                'Mean probability': p.mean(), 'Best parameters': json.dumps(params,sort_keys=True)})
            actual, predicted = calibration_curve(y,p,n_bins=10,strategy='uniform')
            curves.append((model,strategy,predicted,actual))
    report = {'completed': len(rows), 'expected': len(MODELS)*len(STRATEGIES), 'missing': missing}
    (output_dir/'status.json').write_text(json.dumps(report,indent=2))
    if not rows:
        print('No model outputs found. See results/README.md for the required format.')
        return pd.DataFrame()
    table = pd.DataFrame(rows)
    table.to_csv(output_dir/'model_comparison.csv',index=False)
    costs = table[['Model','Strategy','FP','TP','Calls','Precision','Recall','Training seconds','Training samples','Brier']].copy()
    baseline = costs[costs.Strategy=='baseline'].set_index('Model')
    for col in ['FP','TP','Calls','Precision','Recall','Training seconds','Training samples','Brier']:
        costs['Change in '+col] = costs[col] - costs.Model.map(baseline[col])
    costs['Extra wasted calls per extra subscription'] = (costs['Change in FP']/costs['Change in TP']).where(costs['Change in TP']>0)
    costs.to_csv(output_dir/'cost_comparison.csv',index=False)
    colors = ['#4472C4','#ED7D31','#70AD47']
    for metric in METRICS + ['FP','TP','Calls']:
        ax = table.pivot(index='Model',columns='Strategy',values=metric).reindex(index=MODELS,columns=STRATEGIES).plot.bar(color=colors,figsize=(9,4),rot=15)
        ax.set_title(metric + ' by model and strategy'); ax.set_ylabel(metric)
        ax.set_xlabel(''); ax.legend(title='Strategy'); ax.grid(axis='y',alpha=.2)
        if metric in ['PR-AUC','ROC-AUC','F1','Precision','Recall','Brier']: ax.set_ylim(0,1)
        plt.tight_layout(); plt.savefig(output_dir/(metric.lower().replace(' ','_')+'.png'),dpi=150); plt.close()
    fig, axes = plt.subplots(3,3,figsize=(11,9))
    for i, model in enumerate(MODELS):
        for j, strategy in enumerate(STRATEGIES):
            ax=axes[i,j]; ax.set_title(model+'\n'+strategy,fontsize=9)
            r=table[(table.Model==model)&(table.Strategy==strategy)]
            if r.empty: ax.text(.5,.5,'Missing',ha='center'); ax.set_axis_off(); continue
            matrix=r[['TN','FP','FN','TP']].to_numpy().reshape(2,2)
            ax.imshow(matrix,cmap='Blues',vmin=0,vmax=len(y))
            for a in range(2):
                for b in range(2): ax.text(b,a,str(matrix[a,b]),ha='center',va='center',color='white' if matrix[a,b]>len(y)/2 else 'black')
            ax.set_xticks([0,1],['No','Yes']); ax.set_yticks([0,1],['No','Yes']); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    fig.tight_layout(); fig.savefig(output_dir/'confusion_matrices.png',dpi=150); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    for model,ax in zip(MODELS,axes.ravel()):
        ax.plot([0,1],[0,1],'--',color='gray',label='Perfect calibration')
        for m,s,p,a in curves:
            if m==model: ax.plot(p,a,'o-',label=s,color=colors[STRATEGIES.index(s)])
        ax.set(title=model,xlabel='Mean predicted probability',ylabel='Observed positive rate',xlim=(0,1),ylim=(0,1)); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output_dir/'calibration_curves.png',dpi=150); plt.close(fig)
    print(f'Evaluated {len(rows)}/{len(MODELS)*len(STRATEGIES)} runs. Missing: {missing}')
    return table

if __name__ == '__main__':
    evaluate()
