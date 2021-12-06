#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec  5 01:24:54 2021

@author: victoriamccray
"""

import nilearn
from nilearn import datasets
from nilearn import plotting
from nilearn import image
from nilearn import input_data 
import nibabel as nib
import matplotlib.pyplot as plt
from nltools.data import Brain_Data
from nilearn.connectome import ConnectivityMeasure

cp1_beta = './emotion-data-ABSL/cp001/betas_denoised_smoothed_preprocessed_fMRI_bold.nii.gz'
cp1_beta_unsmoothed = './emotion-data-ABSL/cp001/betas_unsmoothed.nii.gz'
cp1_beta_disgust_neutral = './emotion-data-ABSL/cp001/cp001_beta_disgust_neutral_c0.nii.gz'
cp1_beta_disgust_congruent = './emotion-data-ABSL/cp001/cp001_beta_disgust_congruent_c0.nii.gz'
cp1_beta_disgust_incongruent = './emotion-data-ABSL/cp001/cp001_beta_disgust_incongruent_c0.nii.gz'

img = nib.load(cp1_beta)
img.shape


msdl_atlas = datasets.fetch_atlas_msdl()
atlas_filename = msdl_atlas.maps

display = plotting.plot_stat_map(image.index_img(atlas_filename,1),
                                 colorbar=True,
                                 title="DMN nodes in MSDL atlas")

# probabilistic atlas
#plotting.plot_prob_atlas(atlas_data.maps)


# use nifti maps attribute for less strict, overlapping regional boundaries
# passes in maps of regions of interest based on nilearn brain atlas
masker = input_data.NiftiMapsMasker(
    msdl_atlas.maps, resampling_target="data",
    t_r=2, detrend=True).fit()



#cp1_beta_data = Brain_Data(cp1_beta)

# now considers 39 regions of interests
# data is transformed for 168 volumes for 39 regions
# dimensions are flipped (transformed)

####roi_time_series = masker.transform(cp1_beta_data)
roi_time_series = masker.transform(cp1_beta)


correlation_measure = ConnectivityMeasure(kind='correlation')
correlation_matrix = correlation_measure.fit_transform([roi_time_series])[0]

plotting.plot_matrix(correlation_matrix, labels=msdl_atlas.labels,
                    vmax=0.8, vmin=-0.8, colorbar=True)


# shows connectome of regions??? what does it mean??
plotting.view_connectome(correlation_matrix, edge_threshold=0.2,
                        node_coords=msdl_atlas.region_coords)

#roi_time_series = masker.transform(cp1_beta_disgust_neutral)
#plotting.plot_stat_map(cp1_beta)


#mean_image = image.mean_img(cp1_beta_disgust_neutral)
#plotting.view_img(mean_image, threshold=None)

#roi_time_series.shape

#plotting.plot_prob_atlas(msdl_atlas.maps)

