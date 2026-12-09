"""Regenerate final-report figures from saved bootstrap summaries; no inferred scores."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/figures/report_revised'; OUT.mkdir(parents=True,exist_ok=True)
BLUE,ORANGE,INK='#2366A8','#C55D20','#202B36'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':11,'axes.titleweight':'bold','axes.labelsize':10,'legend.frameon':False,'savefig.facecolor':'white'})
def read(n):
 with (ROOT/'reports/stats'/n).open() as f:return list(csv.DictReader(f))
def save(fig,n):
 for ext in ('png','pdf'):fig.savefig(OUT/f'{n}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.12)
 plt.close(fig)
def box(ax,x,y,w,h,title,body,color=INK):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=0.025',facecolor='white',edgecolor=color,lw=1.4))
 ax.text(x+w/2,y+h-.12,title,ha='center',va='top',weight='bold',fontsize=11,color=color)
 ax.text(x+w/2,y+h-.4,body,ha='center',va='top',fontsize=10,linespacing=1.45,color=INK)
def arrow(ax,a,b):ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'#637383','lw':1.5})
# Explicit before/after matrix: one changed factor, fixed image membership.
fig,ax=plt.subplots(figsize=(6.5,3.4));ax.set(xlim=(0,6.5),ylim=(0,3.4));ax.axis('off')
ax.text(2.35,3.12,'Original data',ha='center',weight='bold',fontsize=12,color=INK)
ax.text(5.15,3.12,'JPEG-controlled data',ha='center',weight='bold',fontsize=12,color=INK)
ax.plot([.05,6.45],[2.86,2.86],color='#ABB6BF',lw=1)
ax.text(.08,2.32,'Real images',weight='bold',fontsize=11,va='center')
ax.text(2.35,2.32,'JPEG',ha='center',va='center',fontsize=15,color=INK)
ax.text(5.15,2.32,'JPEG',ha='center',va='center',fontsize=15,color=INK)
arrow(ax,(3.02,2.32),(4.4,2.32))
ax.text(3.72,2.52,'Unchanged',ha='center',fontsize=9,color='#586674')
ax.plot([.05,6.45],[1.94,1.94],color='#DCE1E5',lw=.8)
ax.text(.08,1.43,'Generated\nimages',weight='bold',fontsize=11,va='center',linespacing=1.3)
ax.text(2.35,1.43,'PNG',ha='center',va='center',fontsize=15,color=BLUE,weight='bold')
ax.text(5.15,1.43,'JPEG',ha='center',va='center',fontsize=15,color=ORANGE,weight='bold')
arrow(ax,(3.02,1.43),(4.4,1.43))
ax.text(3.72,1.64,'Re-encode once',ha='center',fontsize=9,color=ORANGE)
ax.text(5.15,1.04,'Quality 96  •  4:4:4',ha='center',fontsize=10,color=ORANGE)
ax.plot([.05,6.45],[.73,.73],color='#ABB6BF',lw=1)
ax.text(3.25,.39,'Same image IDs, real/AI labels and train/dev/test assignments',ha='center',fontsize=10,weight='bold')
ax.text(3.25,.07,'Shared size and RGB filters apply to both conditions.',ha='center',fontsize=10,color='#586674')
save(fig,'shortcut_concept')
# Counts are reproduced from the report; arithmetic reconciles to the final split table.
fig,ax=plt.subplots(figsize=(6.5,5));ax.set(xlim=(0,6.5),ylim=(0,5));ax.axis('off')
stages=[('336,000 source files','168,000 real + 168,000 generated'),('335,877 after integrity and duplicate exclusions','3 unreadable generated; 17 real train/test overlaps;\n103 additional real training duplicates excluded'),('320,600 after size and color filters','12,806 small real images; 2,471 additional\nnon-RGB real images excluded')]
for y,(title,body) in zip([3.9,2.55,1.2],stages):
 box(ax,.1,y,6.3,1.0,title,body)
 if y>1.3:arrow(ax,(3.25,y-.03),(3.25,y-.32))
ax.text(3.25,.7,'Train 277,910     Dev 30,907     Test 11,783',ha='center',weight='bold',fontsize=11)
ax.text(3.25,.25,'Train/dev assignment precedes size and color filtering.\nThe same image IDs are used in both training conditions.',ha='center',fontsize=9,linespacing=1.4)
save(fig,'cleaning_flow')
fig,ax=plt.subplots(figsize=(6.5,5.2));ax.set(xlim=(0,6.5),ylim=(0,5.2));ax.axis('off')
ax.text(3.25,4.94,'Shared image IDs and fixed train/dev/test assignments',ha='center',weight='bold',fontsize=11)
box(ax,.1,3.55,2.95,1.05,'Biased training','Real JPEG + generated PNG',BLUE)
box(ax,3.45,3.55,2.95,1.05,'JPEG-controlled training','Real JPEG + generated JPEG\nQ96, 4:4:4',ORANGE)
arrow(ax,(1.6,3.5),(2.4,3.2));arrow(ax,(4.9,3.5),(4.1,3.2))
ax.text(3.25,2.98,'2 conditions × 4 augmentations × 3 models × 3 seeds',ha='center',weight='bold',fontsize=10.5)
ax.text(3.25,2.57,'72 trained detectors',ha='center',weight='bold',fontsize=15,color=BLUE)
ax.text(3.25,2.1,'Augmentations: none; JPEG; blur + resize + noise; all\nModels: fine-tuned ResNet-18; frozen CLIP and DINOv2 probes',ha='center',fontsize=10,linespacing=1.5)
arrow(ax,(3.25,1.75),(3.25,1.5))
box(ax,.1,.3,6.3,1.12,'Paired evaluation','SD v1.4: clean + 8 distortions  •  7 unseen generators\nGenerated images tested as PNG and as JPEG; real images fixed')
save(fig,'method_overview')
acc={(r['family'],r['tag'],r['condition'],r['augment']):r for r in read('balanced_acc_ci.csv')}
sf={(r['family'],r['tag'],r['augment']):r for r in read('shortcut_fraction_ci.csv')}
um={(r['family'],r['fake_format'],r['condition'],r['augment']):r for r in read('unseen_mean_ci.csv')}
fams=[('resnet18','ResNet-18'),('clip','CLIP probe'),('dinov2','DINOv2 probe')]
# JPEG sweep; legend separated into two rows to keep print-size lettering readable.
fig,axs=plt.subplots(1,3,figsize=(6.5,3.2),sharey=True)
for ax,(f,title) in zip(axs,fams):
 for c,color in [('biased',BLUE),('debiased',ORANGE)]:
  for aug,ls in [('none','-'),('jpeg','--')]:
   rr=[acc[f,'orig__'+q,c,aug] for q in ['clean','jpeg_q95','jpeg_q75','jpeg_q50']]
   ax.plot(range(4),[float(r['estimate']) for r in rr],color=color,ls=ls,marker='o' if c=='biased' else 's',ms=3,label=f'{c}, '+('no aug.' if aug=='none' else 'JPEG aug.'))
   ax.fill_between(range(4),[float(r['ci_lo']) for r in rr],[float(r['ci_hi']) for r in rr],color=color,alpha=.18)
 ax.set_title(title);ax.set_xticks(range(4),['Clean','95','75','50'],fontsize=9);ax.set_ylim(.45,1.02);ax.grid(alpha=.2)
axs[0].set_ylabel('Balanced accuracy')
fig.supxlabel('Test JPEG quality (both classes compressed)',y=.17,fontsize=10)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,fontsize=9,bbox_to_anchor=(.5,-.04))
fig.subplots_adjust(bottom=.32,wspace=.16);save(fig,'jpeg_quality')
# Core gain contrast, in percentage points with paired bootstrap CIs.
fig,axs=plt.subplots(1,2,figsize=(6.5,3.6),sharey=True)
for ax,(f,title) in zip(axs,fams[:2]):
 rr=[sf[f,'orig__'+q,'jpeg'] for q in ['jpeg_q95','jpeg_q75','jpeg_q50']];x=np.arange(3)
 for offset,key,lo,hi,col,label in [(-.19,'gain_biased','gb_lo','gb_hi',BLUE,'Biased'),(.19,'gain_debiased','gd_lo','gd_hi',ORANGE,'JPEG-controlled')]:
  est=np.array([100*float(r[key]) for r in rr]);lower=np.array([100*float(r[lo]) for r in rr]);upper=np.array([100*float(r[hi]) for r in rr])
  ax.bar(x+offset,est,.35,color=col,label=label,yerr=[est-lower,upper-est],capsize=2)
 for i,r in enumerate(rr):ax.text(i,53,'SF '+f"{0.0 if abs(float(r['shortcut_fraction'])) < 0.005 else float(r['shortcut_fraction']):.2f}",ha='center',fontsize=9)
 ax.set_xticks(x,['Q95\nMild','Q75','Q50\nStrong']);ax.set_ylim(0,59);ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
axs[0].set_ylabel('JPEG augmentation gain (points)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,fontsize=10)
fig.subplots_adjust(bottom=.25,wspace=.15);save(fig,'gain_comparison')
models=[(c,a) for c in ['biased','debiased'] for a in ['none','jpeg','blur_resize_noise','all']]
labels=[('Biased' if c=='biased' else 'Controlled')+' / '+{'none':'none','jpeg':'JPEG','blur_resize_noise':'BRN','all':'all'}[a] for c,a in models]
gens=[('orig','SD1.4*'),('sd15','SD1.5'),('wukong','Wukong'),('midjourney','Midjourney'),('glide','GLIDE'),('vqdm','VQDM'),('adm','ADM'),('biggan','BigGAN')]
fig,axs=plt.subplots(3,1,figsize=(6.5,6.7))
for ax,(f,title) in zip(axs,fams):
 mat=np.array([[float(acc[f,g+'__clean',c,a]['estimate']) for g,_ in gens] for c,a in models])
 ax.imshow(mat,cmap='Blues',vmin=.5,vmax=1,aspect='auto')
 for (i,j),v in np.ndenumerate(mat):ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=9,color='white' if v>.8 else INK)
 ax.set_xticks(range(8),[g for _,g in gens],fontsize=9,rotation=20,ha='right');ax.set_yticks(range(8),labels,fontsize=9);ax.set_title(title,loc='left');ax.axhline(3.5,color='white',lw=2)
fig.subplots_adjust(hspace=.6,left=.25,right=.99,top=.97,bottom=.04);save(fig,'cross_generator_full')
# PNG vs JPEG: larger row labels and one common x-axis title.
fig,axs=plt.subplots(1,3,figsize=(6.5,3.8),sharey=True)
for ax,(f,title) in zip(axs,fams):
 y=np.arange(8)[::-1]
 vals={}
 for fmt,col,mk,label in [('png',BLUE,'o','Generated PNG'),('jpeg',ORANGE,'s','Generated JPEG Q96')]:
  rr=[um[f,fmt,c,a] for c,a in models];est=np.array([float(r['estimate']) for r in rr]);vals[fmt]=est
  ax.errorbar(est,y,xerr=[est-[float(r['ci_lo']) for r in rr],[float(r['ci_hi']) for r in rr]-est],fmt=mk,color=col,ms=4,label=label,zorder=3)
 ax.hlines(y,np.minimum(vals['png'],vals['jpeg']),np.maximum(vals['png'],vals['jpeg']),color='#7A858E',lw=1)
 ax.set_yticks(y,labels,fontsize=9);ax.set_xlim(.6,.95);ax.set_xticks([.6,.7,.8,.9]);ax.grid(axis='x',alpha=.2);ax.set_title(title);ax.axhline(3.5,color='#C5CDD4',lw=1)
fig.supxlabel('Mean balanced accuracy over seven unseen generators',y=.13,fontsize=10)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,fontsize=9)
fig.subplots_adjust(left=.26,bottom=.25,wspace=.18);save(fig,'png_vs_jpeg')
print('Generated seven figure files in PNG and PDF')
