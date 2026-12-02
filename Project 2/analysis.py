from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, confusion_matrix

root = Path(__file__).resolve().parent
# Export the real UCI optical digits subset as a single CSV.
digits = load_digits()
df = pd.DataFrame(digits.data, columns=[f'pixel_{i}' for i in range(64)])
df['digit'] = digits.target
df.to_csv(root/'digits.csv', index=False)
# Check data quality and class counts before modeling.
df = pd.read_csv(root/'digits.csv')
X = df.drop(columns='digit').to_numpy(); y = df.digit.to_numpy()
print('Missing:', df.isna().sum().sum(), 'Range:', X.min(), X.max(), 'Constant pixels:', (X.std(axis=0)==0).sum())
plt.rcParams.update({'font.size':10, 'axes.spines.top':False,'axes.spines.right':False})
def save(name):
    plt.tight_layout(); plt.savefig(root/(name+'.png'), dpi=130, bbox_inches='tight'); plt.close()
fig, axes = plt.subplots(2,5,figsize=(7,3))
for i, ax in enumerate(axes.flat):
    ax.imshow(X[np.where(y==i)[0][0]].reshape(8,8), cmap='gray_r', vmin=0,vmax=16); ax.set_title(str(i)); ax.axis('off')
save('samples')
plt.figure(figsize=(6,3)); plt.bar(range(10),np.bincount(y),color='#0a7975'); plt.xticks(range(10)); plt.xlabel('Digit'); plt.ylabel('Samples'); save('balance')
# Split first; select nonconstant pixels using training data only.
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
keep=Xtr.std(axis=0)>0
# Pixel intensity has a known range of 0–16; scale to 0–1.
A=Xtr[:,keep]/16; B=Xte[:,keep]/16
# Train a fully connected network with a separate internal validation set.
model=MLPClassifier(hidden_layer_sizes=(64,32),activation='relu',solver='adam',max_iter=250,early_stopping=True,validation_fraction=.15,n_iter_no_change=20,random_state=42)
model.fit(A,ytr); pred=model.predict(B)
print('Train/test:',len(A),len(B),'Features:',keep.sum(),'Epochs:',model.n_iter_,'Accuracy:',accuracy_score(yte,pred),'Validation:',model.best_validation_score_,'Counts:',np.bincount(y))
print(confusion_matrix(yte,pred))
plt.figure(figsize=(6,3)); plt.plot(range(1,model.n_iter_+1),model.loss_curve_,color='#0a7975'); plt.xlabel('Epoch'); plt.ylabel('Training loss'); save('loss')
fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay.from_predictions(yte,pred,cmap='GnBu',ax=ax,colorbar=False); save('confusion')
wrong=np.flatnonzero(pred!=yte); fig,axes=plt.subplots(1,min(5,len(wrong)),figsize=(7,2),squeeze=False)
for ax,i in zip(axes.flat,wrong):
    ax.imshow(Xte[i].reshape(8,8),cmap='gray_r',vmin=0,vmax=16); ax.set_title(f'True {yte[i]} / Pred {pred[i]}',fontsize=9); ax.axis('off')
save('errors')
