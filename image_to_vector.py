from nilearn import image, plotting, datasets
from nilearn.image import mean_img, resample_img, get_data, smooth_img
from nilearn.plotting import plot_epi, show, plot_roi, view_img, plot_stat_map
from nilearn.masking import compute_epi_mask
import pandas as pd
import numpy as np

#%%% 
file = 'brain.nii.gz'
file_2 = 'brain_1.nii.gz'

image = mean_img(file)
mask = compute_epi_mask(image)
smoothed_img = smooth_img(image, None)

image_2 = mean_img(file_2)
mask_2 = compute_epi_mask(image_2)
smoothed_img_2 = smooth_img(image_2, None)

#%%

mask_array = get_data(mask)
smoothed_array = get_data(smoothed_img)
image_array = get_data(image)

mask_array2 = get_data(mask_2)
smoothed_array2 = get_data(image_2)
image_array2 = get_data(image_2)

#%% 

def array_to_vector(array_3D):
    '''Turn a NiLearn Image Array to a Vector'''
    v = []
    for array_2D in array_3D:
            for array_1D in array_2D:
                for array_int in array_1D:
                    v.append(array_int)
    return v

#%%

mask_v = array_to_vector(mask_array)
smoothed_v = array_to_vector(smoothed_array)
image_v = array_to_vector(image_array)

mask_v2 = array_to_vector(mask_array2)
smoothed_v2 = array_to_vector(smoothed_array2)
image_v2 = array_to_vector(image_array2)

#%% 

def euclidean(p1, p2):
    '''Euclidean distance measure'''
    # return euclideam distance
    return sum([(x1-x2)**2 for x1,x2 in zip(p1,p2)]) ** 0.5

#%%

print(euclidean(mask_v, mask_v2))
print(euclidean(smoothed_v, smoothed_v2))
print(euclidean(image_v, image_v2))