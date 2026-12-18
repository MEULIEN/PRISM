# Methodology

## 1. Inputs

**Voxel grid.** 300 000 points are sampled on the surface of the metric mesh
and binned into a 64³ grid centred on the bounding box, with pitch = longest
extent / 60. Voxels that cannot be reached from the grid corner without
crossing surface voxels form the solid; enclosed holes are filled to obtain
the integration domain Ω.

**Object descriptors (28).** From the mesh: logs of the sorted extents, of
the bounding-box, convex-hull, voxel-filled, voxel-shell and signed volumes
and of the surface area, and seven log ratios. From the grid: logs of the
solid, surface and filled volumes, their ratios, statistics of the depth
below the surface, number of solid voxels, pitch.

**Views and image features.** Ten 448-pixel views are rendered (eight orbit
views, two close-ups). Frozen encoders give, per image, the pooled SigLIP
so400m embedding (1 152-d, L2-normalised) and the DINOv3 ViT-L/16 patch map
(28 × 28 × 1 024). The global embedding of an image set is the mean of the
normalised SigLIP embeddings concatenated with the mean of the normalised
mean patch features (2 176-d).

**Appearance lifting.** Every surface voxel is projected into every view. A
voxel is visible when no other surface voxel lies more than two voxels in
front of it in its image cell (z-buffer over the surface voxels). Its feature
is the mean of the bilinearly interpolated DINOv3 patch map over the views
that see it. A PCA fitted without labels on 300 visible surface voxels per
development object reduces the features to 128 components, scaled by the
standard deviation of the first component.

## 2. Mass model

    ln m̂ = ln V_filled + f(descriptors, dataset indicator) + g(image embedding)

`f` is a ridge regression of the log bulk density on the standardised
descriptors and a one-hot dataset indicator. `g` is a ridge regression on the
standardised image embedding, fitted to the out-of-fold residual of `f`
(five random inner folds). The image is the photograph when the dataset
provides one (XDen-1K), otherwise the mean over the ten renders. The ridge
penalty is selected by leave-one-out among 16 values between 0.1 and 10⁴. One
model is fitted for the three datasets together.

Training targets: XDen-1K — mass of the registered X-ray reconstruction
(integral of the reconstructed field, not weighed); ALLSIDES and YCB —
weighed mass.

## 3. Density field

The field is a unit-mass distribution `q` over the voxels of Ω;
`ρ(x) = m̂ q(x) / ΔV`.

**Per-voxel features (316).**

| Group | Size | Content |
|---|---|---|
| `geometry` | 10 | depth below the surface (m, relative, log), position in the bounding box (signed, absolute, norm) |
| `appearance` | 256 | 128 PCA components of the lifted feature of the nearest surface voxel, and their difference from the object mean |
| `descriptors` | 28 | object descriptors |
| `context` | 10 | solid chord lengths along the axes, shortest chord (m, log, relative), shortest / longest, local solid fraction (5³, 11³), mean depth (5³) |
| `multiscale` | 12 | solid fraction (21³, 31³), mean depth (11³, 21³), position relative to the centroid in gyration radii (+ norm), depth / local maximum depth, relative cross-section area per axis |

**Target.** Relative density `d = ρ_ref / mean_Ω(ρ_ref)`, clipped to [0, 8].

**Tree field.** Histogram gradient boosting (400 trees, 24 leaves, learning
rate 0.06, at least 40 samples per leaf, L2 penalty 1), squared error, 1 000
random voxels per training object, each object weighted by its registration
IoU; output floored at 0.02; three seeds averaged.

**Neural field.** MLP 316-256-256-128-1 with SiLU activations on standardised
inputs clipped to ±8; output `softplus(· + 0.55) + 0.02`. One optimisation
step uses all voxels of one object, so the centre of mass `c(q)` and the
inertia per unit mass `I(q)` are differentiable. Loss, weighted by the
registration IoU of the object:

    mean|d̂ − d| + mean(d̂ − d)² + 20 · ‖c(q) − c_ref‖ / diagonal + 3 · ‖I(q) − I_ref‖_F / ‖I_ref‖_F

AdamW (learning rate 10⁻³, weight decay 10⁻⁴), one-cycle schedule up to
2·10⁻³, gradient-norm clipping at 5, 60 epochs; three seeds averaged.

**Hybrid field.** `q ∝ sqrt(q_tree · q_neural)` on Ω (each member floored at
10⁻¹²), normalised to unit mass.

## 4. Physical quantities

    m = Σ ρ(x) ΔV = m̂                      (exact by construction)
    c = Σ q(x) x
    I = m̂ Σ q(x) (‖r‖² 1 − r rᵀ),  r = x − c

Properties that hold by construction: ρ ≥ 0; ρ = 0 outside Ω; the integral of
ρ equals the predicted mass; the centre of mass and the inertia come from the
same field; all quantities are in the metric mesh frame.

## 5. How the field model was chosen

Candidates were compared on the development objects (three-fold
out-of-fold) by **centre-of-mass error and inertia error**, not by a
density score. A candidate was retained only if it improved a primary
measure with a Holm-corrected paired test, with the same sign for each of
three seeds, and if the improvement was confirmed on the confirmation
objects, scored once with models trained on the development objects.
Density scores (L1, L2, MAE) were reported but did not decide: in the
experiments, variants with a better density score did not always improve
the physical quantities, and the neural field has a worse density score
than the trees with an equal or better inertia.

The mass integrated from a field trained on absolute density was less
accurate than the separate mass model, which is why the field is a unit-mass
distribution.
