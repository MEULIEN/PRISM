# Final results summary

All numbers come from the result files of the study; the registry `final_experiment_registry.csv` holds one row per experiment.

## 1. Final system

Density distribution: hybrid of a boosted-tree and a neural per-voxel model (voxel-wise geometric mean, three seeds each). Mass: two-stage ridge regression on shape descriptors and an image embedding.

### Density distribution, centre of mass, inertia — 336 XDen-1K confirmation objects

| System | CoM error (% diagonal) | Inertia error | L1 distance | Local density error (g/cm³) |
|---|---|---|---|---|
| Homogeneous solid | 2.88 | 0.111 | 0.377 | 0.675 |
| Trees, basic features (earlier field) | 2.38 | 0.076 | 0.298 | 0.579 |
| Tree member | 2.29 | 0.074 | 0.296 | 0.576 |
| Neural member | 2.32 | 0.073 | 0.305 | 0.593 |
| **Hybrid (final)** | **2.25** | **0.072** | **0.292** | **0.572** |

Hybrid against the earlier field: CoM −5.4 % (Holm-adjusted p 0.026), inertia −5.6 % (p 0.002). Against the homogeneous solid: CoM −22 %, inertia −35 %.
The gain is concentrated on objects whose mass is off-centre (true CoM offset above 5 % of the diagonal, 65 objects: 8.62 → 5.22 %); for the 194 nearly homogeneous objects (offset below 2 %)
the homogeneous solid is slightly better (0.75 against 0.98 %).

### Mass — five-fold cross-fit

| Dataset (unique objects) | MAE (g) | RMSE (g) | MAPE (%) | Median APE (%) | Mean abs. log error |
|---|---|---|---|---|---|
| XDen-1K (835) | 76 | 159 | 42 | 29 | 0.38 |
| ALLSIDES (181) | 252 | 516 | 59 | 41 | 0.50 |
| YCB (48) | 107 | 191 | 61 | 39 | 0.50 |

The mass model is not better than a ridge regression on the image embedding and the bounding box (0.39 / 0.50 / 0.50).

## 2. Material study (499 development objects; not part of the final system)

Question: does the approximate material of each region tell where the mass is? Regions: six per object, from clustering of surface appearance and position.
Material: answer of a vision-language model to a render with the region highlighted, with probabilities. Changes are for the tree member, against geometry + appearance.

| Input added | Deployable | CoM error | Inertia error |
|---|---|---|---|
| material, object level | yes | +0.6 % (p 0.25) | −0.3 % (p 0.54) |
| material per region, label | yes | +0.3 % (p 0.51) | −0.1 % (p 0.83) |
| material per region, probabilities + uncertainty + density prior | yes | +1.0 % (p 0.36) | −0.3 % (p 0.74) |
| the same, material moved to another region at test time (control) | — | +4.3 % (p 0.004) | +2.0 % (p 0.037) |
| true part geometry, no material (oracle) | no | −21.7 % | −15.3 % |
| true part geometry + predicted material (oracle regions) | no | −18.4 % | −13.8 % |
| density class of the true parts (oracle) | no | −39.0 % | −27.7 % |

Findings:

1. No deployable form of material evidence improves the centre of mass or the inertia, in the tree member or in the complete system (+0.1 % to +0.4 % on CoM against the hybrid).
2. The model reads the evidence (shuffling it at test time hurts) but gains nothing from it; a model trained on shuffled material does as well.
3. Knowing the density class of the true parts would help a lot, and most of that is already obtained from the geometry of the true parts without any material.
   Automatic regions agree with the true parts for 73 % of the volume. Part discovery, not material naming, is the limiting step.
4. Material answers separate objects (regions answered "metal": median 2.9 g/cm³, "plastic": 1.0) but not the regions of one object (a "metal" region is 1.02 times as dense as its object).
5. For the mass, material helps a descriptor-only model (0.55 → 0.48) but not the model that has the image embedding (0.405 → 0.406).

Limits: no verified material labels (recognition accuracy unknown; the oracle is a density class from the reference); one vision-language model; development objects only.

## 3. Final optimisation pass (499 development objects; change against the hybrid)

| Candidate | CoM error | Inertia error |
|---|---|---|
| contrast exponent, one value for all objects | exponent 1 selected: unchanged | unchanged |
| contrast exponent predicted per object | +2.4 % (p 0.24) | +6.1 % (p 0.003) |
| member weights 0.6 / 0.4 and 0.7 / 0.3 | −0.4 % (p 0.15), −0.5 % (p 0.33) | −0.1 %, +0.2 % |
| arithmetic mean; three members | 0.0 %; −0.2 % | 0.0 %; +0.5 % |

No candidate met the decision rule; the frozen hybrid is the final system.

## 4. Figures

`../figures/selected_reproducible_results/`: `f_com.png`, `f_inertia.png` (field results), `f_mass_ecdf.png` (mass), `f_gallery_paper.png` (density slices),
`f_mat_predicted.png`, `f_mat_oracle.png`, `f_mat_order.png` (material study).
