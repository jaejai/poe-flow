# Model inputs

The code reads one CSV row per alloy record and the SEM images listed in that row (`src/data_v2.py`).

## Inputs per modality

- **Composition**: 9 values (Fe, Cr, Ni, Al, Ti, Mo, Zr, C, B in at.%), standardized.
- **Mechanical properties**: 3 values (yield strength in MPa, ultimate tensile strength in MPa, elongation in %), standardized.
- **Experimental conditions**: 2 values (log10 of the SEM magnification, tensile test temperature in deg C), standardized.
- **Microstructure**: 256 x 256 grayscale field cropped from the SEM image at its original resolution, scaled to [0, 1].

## Notes

- Standardization uses the mean and standard deviation of the training rows.
- The information bar at the bottom of each SEM image is cropped off beforehand, and only images at x2,000 or higher are used.
- Each record carries one availability flag per modality. A missing modality is passed as zeros with its flag off and is left out of the product-of-experts fusion.
- Training crops are taken at random positions after an optional rotation; validation and test use the central field. Augmentation settings are in `src/data_v2.py` and `src/diffaugment.py`.
