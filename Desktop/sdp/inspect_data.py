import warnings; warnings.filterwarnings('ignore')
import SimpleITK as sitk
import numpy as np
import os

base_ct = 'real data/extracted/ct_nifti/CT-NIfTI'
base_mr = 'real data/extracted/mr_nifti/MR-NIfTI'

# Check a CT scan
img = sitk.ReadImage(f'{base_ct}/03/1.nii.gz')
arr = sitk.GetArrayFromImage(img)
seg = sitk.ReadImage(f'{base_ct}/03/1.seg.nii.gz')
seg_arr = sitk.GetArrayFromImage(seg)
print('=== CT Subject 03 ===')
print(f'  Image shape: {arr.shape}, dtype: {arr.dtype}')
print(f'  Spacing: {img.GetSpacing()}')
print(f'  Origin: {img.GetOrigin()}')
print(f'  Direction: {img.GetDirection()[:3]}...')
print(f'  Min/Max: {arr.min():.1f} / {arr.max():.1f}, Mean: {arr.mean():.1f}')
print(f'  Seg shape: {seg_arr.shape}, unique: {np.unique(seg_arr)}')
print()

# Check MR scans for same subject
for mod in ['T1WI', 'T1-CE', 'T2WI', 'T2-FLAIR', 'DWI']:
    path = f'{base_mr}/{mod}/03/1.nii.gz'
    if os.path.exists(path):
        img = sitk.ReadImage(path)
        arr = sitk.GetArrayFromImage(img)
        seg = sitk.ReadImage(f'{base_mr}/{mod}/03/1.seg.nii.gz')
        seg_arr = sitk.GetArrayFromImage(seg)
        print(f'=== MR {mod} Subject 03 ===')
        print(f'  Image shape: {arr.shape}, dtype: {arr.dtype}')
        print(f'  Spacing: {img.GetSpacing()}')
        print(f'  Min/Max: {arr.min():.1f} / {arr.max():.1f}, Mean: {arr.mean():.1f}')
        print(f'  Seg unique: {np.unique(seg_arr)}')
        print()
    else:
        print(f'=== MR {mod} Subject 03: NOT FOUND ===')
        print()

# Check variation across a few CT subjects
print('=== CT Shape Variation ===')
for subj in ['03', '10', '20', '30', '40', '50', '60']:
    path = f'{base_ct}/{subj}/1.nii.gz'
    if os.path.exists(path):
        img = sitk.ReadImage(path)
        arr = sitk.GetArrayFromImage(img)
        print(f'  Subject {subj}: shape={arr.shape}, spacing={tuple(round(s,2) for s in img.GetSpacing())}, range=[{arr.min():.0f}, {arr.max():.0f}]')

print()
print('=== MR T1WI Shape Variation ===')
for subj in ['03', '10', '20', '30', '40', '50']:
    path = f'{base_mr}/T1WI/{subj}/1.nii.gz'
    if os.path.exists(path):
        img = sitk.ReadImage(path)
        arr = sitk.GetArrayFromImage(img)
        print(f'  Subject {subj}: shape={arr.shape}, spacing={tuple(round(s,2) for s in img.GetSpacing())}, range=[{arr.min():.0f}, {arr.max():.0f}]')
