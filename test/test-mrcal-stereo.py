#!/usr/bin/env python3

r'''Functional test of the mrcal-stereo tool

We render a trivial synthetic scene (a textured fronto-parallel plane at a known
range; see test_calibration_helpers.synthetic_stereo_scene()), run mrcal-stereo on the result (no
--viz), and check that the disparity, range and point cloud it produces match the
known ground truth

Written by Claude
'''

import sys
import numpy as np
import numpysane as nps
import os
import subprocess
import tempfile

testdir = os.path.dirname(os.path.realpath(__file__))

# I import the LOCAL mrcal since that's what I'm testing
sys.path[:0] = f"{testdir}/..",
import mrcal
import testutils
import test_calibration_helpers

range_plane = 5.

# I'm testing the LOCAL tree. mrcal-stereo optionally imports other libraries
# (sad5) that link against libmrcal; without this they could pull in a different,
# system-installed libmrcal ahead of the local one
env = dict(os.environ)
env['LD_LIBRARY_PATH'] = f"{testdir}/.." + \
    (":" + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else "")

models,images,ranges_truth_func = \
    test_calibration_helpers.synthetic_stereo_scene(range_plane)


def read_ply_xyz(filename):
    r'''Reads the xyz of a binary little-endian .ply as written by mrcal-stereo'''
    with open(filename,'rb') as f:
        data = f.read()
    header,body = data.split(b'end_header\n', 1)
    header      = header.decode()
    N           = int([l for l in header.splitlines()
                       if l.startswith('element vertex')][0].split()[-1])
    Nbytes_color = 3 if 'property uchar red' in header else \
                   1 if 'property uchar intensity' in header else 0
    dtype = np.dtype([('xyz',np.float32,3), ('color',np.uint8,Nbytes_color)]) \
            if Nbytes_color else np.dtype([('xyz',np.float32,3)])
    return np.frombuffer(body, dtype=dtype, count=N)['xyz'].astype(float)


with tempfile.TemporaryDirectory() as d:

    for i in range(2):
        models[i].write(f"{d}/camera{i}.cameramodel")
        mrcal.save_image(f"{d}/image{i}.png", images[i])

    for rectification in ('LENSMODEL_LATLON', 'LENSMODEL_PINHOLE'):

        outdir = f"{d}/out-{rectification}"
        os.mkdir(outdir)

        # expected disparity is ~ focal*baseline/range = 400*0.5/5 = 40 pixels
        result = subprocess.run( (f"{testdir}/../mrcal-stereo",
                                  "--az-fov-deg",       "60",
                                  "--el-fov-deg",       "40",
                                  "--pixels-per-deg",   "-1",
                                  "--rectification",    rectification,
                                  "--disparity-range",  "0", "80",
                                  "--range-image-limits", "1", "20",
                                  "--write-point-cloud",
                                  "--outdir",           outdir,
                                  f"{d}/camera0.cameramodel",
                                  f"{d}/camera1.cameramodel",
                                  f"{d}/image0.png",
                                  f"{d}/image1.png"),
                                 env            = env,
                                 capture_output = True,
                                 text           = True)

        testutils.confirm_equal(result.returncode, 0,
                                msg=f'mrcal-stereo runs successfully ({rectification})')
        if result.returncode != 0:
            print(result.stdout)
            print(result.stderr)
            continue

        expected_files = ('rectified0.cameramodel',
                          'rectified1.cameramodel',
                          'image0-rectified.png',
                          'image1-rectified.png',
                          'image0-disparity.png',
                          'image0-disparity-uint16-scale16.png',
                          'image0-range.png',
                          'image0-points.ply')
        missing = [f for f in expected_files if not os.path.exists(f"{outdir}/{f}")]
        testutils.confirm_equal(missing, [],
                                msg=f'mrcal-stereo wrote all the expected files ({rectification})')
        if missing:
            continue

        models_rectified = [mrcal.cameramodel(f"{outdir}/rectified{i}.cameramodel")
                            for i in range(2)]
        disparity_scale  = 16
        disparity = mrcal.load_image(f"{outdir}/image0-disparity-uint16-scale16.png",
                                     bits_per_pixel = 16,
                                     channels       = 1).astype(np.int16)

        testutils.confirm_equal(disparity.shape,
                                tuple(models_rectified[0].imagersize()[::-1]),
                                msg=f'disparity image has the rectified-image shape ({rectification})')

        ranges = mrcal.stereo_range(disparity,
                                    models_rectified,
                                    disparity_scale = disparity_scale,
                                    disparity_min   = 0)
        ranges_truth = ranges_truth_func(models_rectified)

        # The matcher doesn't produce valid output near the edges (the
        # disparity search range, the block size, the field of view). I look at
        # the middle of the image only, but I require most of it to be valid
        H,W = ranges.shape
        sl  = (slice(H//4,3*H//4), slice(W//3,3*W//4))
        r       = ranges      [sl]
        r_truth = ranges_truth[sl]
        valid   = r > 0

        testutils.confirm( np.mean(valid) > 0.9,
                           msg=f'Most of the central region has valid ranges ({rectification})')

        err = np.abs(r[valid] - r_truth[valid]) / r_truth[valid]
        testutils.confirm( np.median(err) < 0.02,
                           msg=f'Median range error is <2% ({rectification}): {np.median(err)*100:.2f}%')
        testutils.confirm( np.percentile(err,95) < 0.05,
                           msg=f'95th-percentile range error is <5% ({rectification}): {np.percentile(err,95)*100:.2f}%')

        # The point cloud is in the "ref" frame, which here is cam0. The plane
        # is at z=range_plane there
        p = read_ply_xyz(f"{outdir}/image0-points.ply")
        testutils.confirm( len(p) > 0.5 * models[0].imagersize().prod() * 0.1,
                           msg=f'Point cloud is non-trivial ({rectification})')
        testutils.confirm_equal(np.median(p[:,2]), range_plane,
                                eps = range_plane*0.02,
                                msg=f'Point cloud lies on the plane at the correct depth ({rectification})')

testutils.finish()
