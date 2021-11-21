#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 21 13:20:48 2021

@author: victoriamccray
"""

from nilearn import plotting
from nilearn import image
from nilearn.image import smooth_img

func_filename = "sub-control01_func_sub-control01_task-music_run-1_bold.nii"

#plotting.plot_img(func_filename)

test_3d = image.index_img(func_filename, 0)


#print(image.load_img(func_filename).shape)

print(test_3d.shape)

plotting.plot_stat_map(test_3d)

