# Pipelines

End-to-end, cohort-scale batch pipelines built on top of the {doc}`Main API Reference
<../api/index>`. Each pipeline runs identically whether dispatched locally or across an SGE
cluster (`--submit local|sge`), with per-subject array-job dispatch and dependency chaining
when running on a cluster.

```{toctree}
:maxdepth: 2
:hidden:

pesa-health
neurovasq
neurovasq-hemodynamics
neurovasq-morphometrics
neurovasq-autoqc
topbrain
cvit
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} {octicon}`flame` PESA-Health
:link: pesa-health
:link-type: doc
Whole-body CT/PET and Dixon fat quantification — TotalSegmentator-based segmentation, SUV
and volume measurement, batch QC.
:::

:::{grid-item-card} {octicon}`pulse` NeuroVasQ
:link: neurovasq
:link-type: doc
4D-flow MRI hemodynamics — eICAB segmentation, FSL registration, centerline-based flow
measurement, and TOF morphometrics, in 12 chainable stages.
:::

:::{grid-item-card} {octicon}`beaker` TopBrain
:link: topbrain
:link-type: doc
36-class whole-brain vessel segmentation for the ToPBrain / ToPAneu challenges —
self-supervised pre-training with nnssl, nnU-Net fine-tuning with selectable losses, and a
Grand Challenge submission container.
:::

:::{grid-item-card} {octicon}`cpu` CViT
:link: cvit
:link-type: doc
Convolutional Vision Transformers for any 2D/3D segmentation dataset — conv tokenizers
(hierarchical, intra-patch, linear), SimMIM/MAE pre-training, nnU-Net training and inference,
skip controls and an attention-usage probe, portable model export.
:::
::::

```{note}
This section currently covers PESA-Health, NeuroVasQ, TopBrain and CViT. Sibling cohort pipelines already exist in
<../gui/index>`'s Pipelines category) and are planned for future documentation passes.
```
