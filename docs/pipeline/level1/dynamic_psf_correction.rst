Dynamic PSF Correction
======================

Even after correcting the bulk variation across the image in the point spread function (PSF),
the PSF can vary image to image due to pointing jitter.
We correct that by deriving a PSF model for each image and applying it.

Concept
-------

We derive a PSF for each image by looking at the resulting PSF after the static PSF correction
in the center of the image.
We use the same trick as in the static PSF deriving the PSF from stars
but this corrects any residual variation image to image since the model is built for every image independently.

Applying correction
-------------------

The correction is carried out primarily in the ``punchbowl.level1.dynamic_psf.correct_psf_per_image`` function:

.. autofunction:: punchbowl.level1.dynamic_psf.correct_psf_per_image
    :no-index:

If you wish to incorporate this as a Prefect task in a custom pipeline,
using something like the ``punchbowl.level1.dynamic_psf.correct_dynamic_psf_task`` is recommended.
