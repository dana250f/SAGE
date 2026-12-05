"""Propagate Neuromorphometrics atlas labels (MNI space) onto the Kaggle/OASIS population template
via 3D affine registration (SimpleITK, Mattes MI). Produces per-level anatomical region masks."""
import numpy as np, json, os, sys
from PIL import Image
import importlib.util
import SimpleITK as sitk
from paths import DATA, INDEX, TEMPLATE, ATLAS_LABELS, HERE, need
# usage: python build_masks.py [z_spacing]   (the paper uses 1.0)
# The MNI152 template and Neuromorphometrics atlas ship with the atlasreader package; only its data folder is used
# (importing atlasreader itself fails with recent nilearn versions, so the folder is located without importing it).
_spec=importlib.util.find_spec('atlasreader')
if _spec is None: raise SystemExit('pip install atlasreader (needed only for its MNI152 template and atlas files)')
D=os.path.join(_spec.submodule_search_locations[0],'data')+os.sep
root=DATA+os.sep
R=json.load(open(need(INDEX,'run: python build_kaggle_index.py')))
T=np.zeros((32,208,176),np.float64); n=np.zeros(32)
for r in R:
    T[r['level']]+=np.asarray(Image.open(root+r['file']).convert('L'),dtype=np.float64); n[r['level']]+=1
T/=n[:,None,None]
np.save(TEMPLATE,T.astype(np.float32))
# fixed image: array (z,y,x) -> sitk uses (x,y,z). put anterior up: row 0 = anterior. flip y so y increases anterior? just set direction
fixed=sitk.GetImageFromArray(T.astype(np.float32)); fixed.SetSpacing((1.0,1.0,float(sys.argv[1]) if len(sys.argv)>1 else 1.0))
# Flip rows so that +y index corresponds to anterior->posterior; use direction matrix: x right, y posterior (row down), z superior
fixed.SetDirection(tuple(float(v) for v in os.environ.get("DIRN","1,0,0,0,-1,0,0,0,1").split(",")))
mni=sitk.ReadImage(D+'templates/MNI152_T1_1mm_brain.nii.gz', sitk.sitkFloat32)
atl=sitk.ReadImage(D+'atlases/atlas_neuromorphometrics.nii.gz')
init=sitk.CenteredTransformInitializer(fixed,mni,sitk.AffineTransform(3),sitk.CenteredTransformInitializerFilter.MOMENTS)
reg=sitk.ImageRegistrationMethod()
reg.SetMetricAsMattesMutualInformation(32); reg.SetMetricSamplingStrategy(reg.RANDOM); reg.SetMetricSamplingPercentage(0.2,seed=0)
reg.SetInterpolator(sitk.sitkLinear)
reg.SetOptimizerAsRegularStepGradientDescent(1.0,1e-4,400,relaxationFactor=0.6)
reg.SetOptimizerScalesFromPhysicalShift()
reg.SetShrinkFactorsPerLevel([4,2,1]); reg.SetSmoothingSigmasPerLevel([2,1,0])
# first rigid+scale (similarity) then affine
sim=sitk.Similarity3DTransform(); sim.SetCenter(init.GetCenter()); sim.SetTranslation(init.GetTranslation())
reg.SetInitialTransform(sim,inPlace=False); t1=reg.Execute(fixed,mni)
print('sim metric',reg.GetMetricValue())
aff=sitk.AffineTransform(3); aff.SetCenter(sim.GetCenter())
m=sitk.CompositeTransform([t1]); 
reg2=sitk.ImageRegistrationMethod(); 
reg2.SetMetricAsMattesMutualInformation(32); reg2.SetMetricSamplingStrategy(reg2.RANDOM); reg2.SetMetricSamplingPercentage(0.2,seed=0)
reg2.SetInterpolator(sitk.sitkLinear); reg2.SetOptimizerAsRegularStepGradientDescent(0.5,1e-5,400,relaxationFactor=0.6); reg2.SetOptimizerScalesFromPhysicalShift()
reg2.SetShrinkFactorsPerLevel([2,1]); reg2.SetSmoothingSigmasPerLevel([1,0])
reg2.SetMovingInitialTransform(t1); reg2.SetInitialTransform(aff,inPlace=True)
reg2.Execute(fixed,mni); print('aff metric',reg2.GetMetricValue())
final=sitk.CompositeTransform([t1,aff])
warped=sitk.Resample(mni,fixed,final,sitk.sitkLinear,0.0)
lab=sitk.Resample(atl,fixed,final,sitk.sitkNearestNeighbor,0)
W=sitk.GetArrayFromImage(warped); L=sitk.GetArrayFromImage(lab)
np.save(os.path.join(HERE,'mni_warped.npy'),W); np.save(ATLAS_LABELS,L.astype(np.int16))
names=dict(l.strip().split(',',1) for l in open(D+'atlases/labels_neuromorphometrics.csv').readlines()[1:])
cnt=np.bincount(L.ravel())
for k in [31,32,47,48,51,52,116,117,170,171,4]:
    if k<len(cnt): print(names[str(k)],cnt[k], 'levels', np.unique(np.where(L==k)[0])[[0,-1]] if cnt[k] else '')
