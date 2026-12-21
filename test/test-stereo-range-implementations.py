#!/usr/bin/env python3

r'''Checks the C and Python implementations of stereo_range()

We render a trivial synthetic scene (test_calibration_helpers.synthetic_stereo_scene()), run the
OpenCV StereoSGBM matcher to get a real disparity image (including invalid
regions), and compare the C and Python stereo_range() implementations on it. We
also check that the ranges agree with the known ground truth

Written largely by Claude, as a rewrite of the earlier test-stereo-range.py

'''

import sys
import numpy as np
import numpysane as nps
import os

testdir = os.path.dirname(os.path.realpath(__file__))

# I import the LOCAL mrcal since that's what I'm testing
sys.path[:0] = f"{testdir}/..",
import mrcal
import testutils
import test_calibration_helpers
import cv2


range_plane = 5.

models,images,ranges_truth_func = \
    test_calibration_helpers.synthetic_stereo_scene(range_plane)

# This is a hard-coded property of the OpenCV StereoSGBM implementation
disparity_scale = 16

for rectification_model in ('LENSMODEL_LATLON',
                            'LENSMODEL_PINHOLE',
                            ):

    models_rectified = \
        mrcal.rectified_system(models,
                               az_fov_deg          = 60,
                               el_fov_deg          = 40,
                               pixels_per_deg_az   = -1,
                               pixels_per_deg_el   = -1,
                               rectification_model = rectification_model)
    rectification_maps = mrcal.rectification_maps(models, models_rectified)
    images_rectified   = [mrcal.transform_image(images[i], rectification_maps[i])
                          for i in range(2)]
    ranges_truth       = ranges_truth_func(models_rectified)

    H,W = images_rectified[0].shape[:2]

    # A set of arbitrary pixels to use for the sparse tests
    q = np.array(((W//2, H//2),
                  (W//3, H//2),
                  (2*W//3, H//3),
                  (W//2, 2*H//3),
                  (W//4, H//4),
                  (3*W//4, 3*H//4),
                  (5,    5),          # invalid: edge
                  (W-5,  H-5)))       # invalid: edge

    # expected disparity is ~ focal*baseline/range = 400*0.5/5 = 40 pixels
    disparity_max = 80
    for disparity_min in (0,10,):

        # round to nearest multiple of disparity_scale. The OpenCV StereoSGBM
        # implementation requires this
        num_disparities = disparity_max - disparity_min
        num_disparities = disparity_scale*round(num_disparities/disparity_scale)

        stereo_sgbm = \
            cv2.StereoSGBM_create(minDisparity   = disparity_min,
                                  numDisparities = num_disparities)
        disparity = stereo_sgbm.compute(*images_rectified)
        mask_valid = \
            (disparity > 0) * \
            (disparity >= disparity_min*disparity_scale) * \
            (disparity <= disparity_max*disparity_scale)

        testutils.confirm( np.sum(mask_valid) > 0.5*mask_valid.size,
                           msg=f'The matcher produced valid disparities: rectification_model={rectification_model} disparity_min={disparity_min}')
        testutils.confirm( not np.all(mask_valid),
                           msg=f'The matcher produced some invalid disparities (so we test their handling): rectification_model={rectification_model} disparity_min={disparity_min}')

        kwargs = dict(disparity_scale = disparity_scale,
                      disparity_min   = disparity_min)

        ranges_dense = \
            mrcal.stereo_range( disparity,
                                models_rectified,
                                **kwargs)
        ranges_dense_python = \
            mrcal.stereo._stereo_range_python( disparity,
                                               models_rectified,
                                               **kwargs)
        ranges_sparse = \
            mrcal.stereo_range( disparity[q[:,1], q[:,0]],
                                models_rectified,
                                qrect0 = q,
                                **kwargs)
        ranges_sparse_python = \
            mrcal.stereo._stereo_range_python( disparity[q[:,1], q[:,0]],
                                               models_rectified,
                                               qrect0 = q,
                                               **kwargs)

        msg_suffix = f'rectification_model={rectification_model} disparity_min={disparity_min}'

        testutils.confirm_equal( ranges_dense,
                                 ranges_dense_python,
                                 worstcase = True,
                                 eps = 1e-3,
                                 msg=f'Dense stereo_range() matches in C and Python: {msg_suffix}')

        testutils.confirm_equal( ranges_sparse,
                                 ranges_sparse_python,
                                 worstcase = True,
                                 eps = 1e-3,
                                 msg=f'Sparse stereo_range() matches in C and Python: {msg_suffix}')

        testutils.confirm_equal( ranges_sparse,
                                 ranges_dense[q[:,1], q[:,0]],
                                 worstcase = True,
                                 eps = 1e-3,
                                 msg=f'Sparse and dense stereo_range() match: {msg_suffix}')

        testutils.confirm_equal( ranges_dense > 0,
                                 mask_valid,
                                 msg=f'Dense stereo_range() invalid values handled correctly: {msg_suffix}')
        testutils.confirm_equal( ranges_dense_python > 0,
                                 mask_valid,
                                 msg=f'Dense stereo_range() in Python: invalid values handled correctly: {msg_suffix}')
        testutils.confirm( np.all(ranges_dense[~mask_valid] == 0.),
                           msg=f'Dense stereo_range() values are all 0 in invalid areas: {msg_suffix}')

        # Ground truth, away from the edges where the matching is unreliable
        sl    = (slice(H//4,3*H//4), slice(W//3,3*W//4))
        valid = mask_valid[sl]
        err   = np.abs(ranges_dense[sl][valid] - ranges_truth[sl][valid]) / ranges_truth[sl][valid]
        testutils.confirm( np.median(err) < 0.02,
                           msg=f'Dense ranges match the ground truth: {msg_suffix}: median error {np.median(err)*100:.2f}%')

testutils.finish()
