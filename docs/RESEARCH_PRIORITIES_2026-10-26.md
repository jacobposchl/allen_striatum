# Findings to preserve and directions for future work

October 26, 2026

These are the findings we want to keep in view as we decide what to do next. The strongest immediate direction is **lick-relative timing, how it changes during a recording, and how that change depends on choice and outcome**. The **shared embedding direction associated with December 10 MOp6b unit 598** is another major priority, especially its organization of striatal responses, transfer across recordings, and relationship to running.

Population latent geometry remains an important modeling direction. We want a representation that captures both the variety of responses across neurons and the changes in an individual neuron's response across trials.

The observations below preserve the current reading of the figures. Terms such as “encoding,” “groups,” and “drift” describe patterns to understand further, rather than established mechanisms or discrete biological cell classes. The shared-direction metrics in note 10 were checked against the saved results; the other observations have not been reanalyzed for this note.

## 1. Population latent geometry and local trial reconstruction

We should continue examining population latent geometry and whether changes to the approach can make it more useful. Local trial codes reconstruct well. This is an important proof of possibility: trial-to-trial response variability can be reconstructed in the current setup.

The next question is whether we can expand that approach into something more general and interpretable. The central challenge is to represent both:

- The variety of neurons' response types around trials.
- Neuron-specific variability and changes across different trials throughout the recording.

Being able to capture both would be important. We should prioritize architecture, sampling, and objective design, rather than treating increases or decreases in latent dimensionality as the main solution. Successful local reconstruction motivates this work; generalization remains something to establish.

## 2. Dynamic latents with forecasting and functional-state geometry

The dynamic latents trained with both forecasting and functional-state geometry look interesting. There appears to be organization or clustering associated with meaningful trial choice and outcome.

We should investigate this further alongside the population-geometry question in note 1: can that organization help represent interpretable trial structure while retaining individual neurons' response diversity and trial-to-trial changes?

Reference: [December 10 dynamic latent UMAP panels][dynamic-geometry].

## 3. What organizes the trial-level learned embeddings

Two of the clearest features organizing the trial-level learned-embedding UMAP groups appear to be **the fraction of spikes after the cue** and **which cue phases contain spikes**. We should explicitly preserve this observation.

The embeddings also show clear organization by anatomical region and recording time, with some weaker organization by recorded cell label. These embeddings are an important direction to revisit. We should understand how these properties relate to one another and to the response patterns of individual neurons.

References: [activity diagnostics][embedding-activity], [anatomy and label diagnostics][embedding-metadata], and [recording-time UMAP][embedding-time].

## 4. Main biological priority: lick-relative timing and its changes

Neurons often have distinct preferred firing phases around licking bouts. Their response patterns differ substantially, and an individual neuron's preferred time can change over the recording.

Crucially, this timing organization and its changes depend on **choice and outcome**. This is the most informative biological result to pursue. We should describe both the differences between neurons and the changes within a neuron, keeping left reward, left omission, right reward, and right omission separate.

## 5. Similar timing organization in March 31; another session to examine

The March 31 recording also shows similar lick-relative timing organization over recording time. This makes it an important comparison with December 10.

We should eventually examine the **April 8 session**, as requested in these notes. Confirm its exact recording identifier before starting that comparison. The existing shared-direction transfer result uses **April 9, 2025**, which is a separate reference and should not silently replace the proposed April 8 follow-up.

References: [March 31 timing groups][mar31-groups] and [cross-session timing comparison][session-comparison].

## 6. March 31: a group changes from pre-lick to post-lick timing

In March 31, some neurons appear to change their preferred peak lag substantially over the recording. A particularly interesting example is **cluster 2 in right-omission trials**, where the preferred timing appears to move from before the lick to after the lick.

We should investigate this group and the individual neurons contributing to it. This is a concrete example of the recording-time changes we want to understand. “Cluster 2” refers to this session and analysis; the number does not establish a correspondence to cluster 2 elsewhere.

Reference: [March 31 timing groups][mar31-groups].

## 7. December 10: unit 159 and other examples of timing drift

**Unit 159** is a clear example of a neuron that responds across trial conditions, while its timing relative to licking and its drift during the recording depend on choice and outcome. We should explain why the lick-relative timing in left-omission and left-reward trials changes so much over the session.

Units **136, 132, and 386** provide other examples of this drifting pattern. These are useful individual-neuron anchors for the population result. To understand them, we need to separate choice and outcome rather than average across all trials.

References: [unit 159 and similar profiles][unit159] and [other changing single-unit examples][changing-units].

## 8. Highlight the timing-group figure and its D1/D2 composition

The figure **“Groups of units with similar lick-relative timing over time”** is useful for showing the different kinds of lick-relative responses and how they evolve during the recording.

The apparently even representation of D1 and D2 neurons within the subgroups is especially worth preserving and examining. The visual impression is that the functional timing groups contain both labels, rather than mapping directly onto D1 versus D2. We should retain the recorded counts when describing how balanced each subgroup is; visual balance alone does not establish equal proportions.

Reference: [December 10 timing groups][dec10-groups].

## 9. Highlight the licking-bout-onset PSTH figure

The figure **“Trial-averaged firing around licking-bout onset”** is a strong illustration of the diversity of neuronal responses around licking bouts. It should be kept as a central descriptive figure for the differences in response timing and shape.

Reference: [trial-averaged bout-onset firing][bout-psth].

## 10. Major direction: MOp6b unit 598 and a shared embedding axis

Looking beyond ACB and CP, neurons in MOp and other recorded regions show interesting diversity around cue onset, including changes throughout the recording. One motivation is the possibility that these regions provide input to striatum. The present response correlations do not establish that a particular recorded neuron projects to the recorded striatal cells.

**December 10 MOp6b unit 598** is a particularly useful reference. Ordering striatal neurons by the similarity of their licking-bout-onset responses to this neuron's response separates different striatal response patterns clearly.

That similarity is also represented by a direction in learned embedding space. A single linear readout shared across conditions predicts each neuron–condition observation's correlation with the reference PSTH, with pooled held-out performance of **R² = 0.4183** and **r = 0.6472**—approximately the **0.42 and 0.65** highlighted in these notes. The saved evaluation contains **1,055 neuron–condition observations from 303 neurons**, with all conditions from a neuron held together during validation. The target is the correlation between bout-onset PSTHs over **−1 to +3 seconds**, rather than a direct measure of synaptic connectivity or moment-to-moment spike-train coupling.

The held-out metric evaluates this shared readout approach. The displayed direction is subsequently fit using the available source neurons for description and transfer.

Three observations make this a major priority:

- **“Bout-onset PSTHs ordered by shared embedding direction”** shows clear response organization along the direction.
- The UMAP colored by position along the shared direction shows a clear gradient.
- Applying the direction to another recording also appears to organize its bout-onset responses. The saved transfer figure is from April 9; its visual organization is a separate result from the December 10 held-out R².

We should preserve this as a promising direction and investigate what functional property the axis represents and how consistently it transfers.

References: [shared-direction PSTHs][shared-psth], [held-out readout figure][shared-readout], [saved metrics][shared-metrics], [UMAP colored by the direction][shared-umap], and [April 9 transfer][apr09-transfer].

## 11. Unit 598 around the beginning and end of licking

The **December 10 licking and MOp6b neuron 598** figure is particularly informative. The current visual interpretation is that this neuron is active around licking-bout onset, relatively inactive through the bout, and active again near its end.

This makes the neuron useful for asking whether the shared axis reflects transitions into and out of licking, or related features of the trial. Onset and offset should remain separate questions until their contributions are clearer.

Reference: [licking and unit 598][licking-598].

## 12. The licking-derived axis also organizes running responses

The licking-derived axis also appears to order responses around running bouts. The organization looks stronger around running onset than offset, with the **low end of the current axis** showing the clearer onset-related response.

This extends the possible interpretation beyond licking alone. However, the degree to which the axis represents onset, offset, or other associated features remains ambiguous. Capturing the onset/offset distinction is still a challenge, and we should not collapse these into one established interpretation.

References: [running onset and offset ordered by the shared axis][running-axis] and [running bouts over recording time][running-timeline].

## How these notes should guide the next work

1. **Prioritize condition-specific timing changes.** Use December 10 unit 159 and units 136, 132, and 386, together with March 31 right-omission cluster 2, as concrete examples. Keep choice, outcome, and recording time explicit.
2. **Develop the shared-axis result.** Connect the organization around unit 598 to the observed lick and running responses, and assess its recurrence across recordings. Distinguish the held-out readout metric from visual response ordering and cross-session transfer.
3. **Keep the descriptive figures central.** Preserve the timing-group, bout-onset PSTH, shared-direction PSTH, unit 598, and running figures as anchors for explaining the results, alongside cell labels and anatomy.
4. **Continue the representation work in parallel as a research direction.** Use the local reconstruction result and the forecast-plus-functional-state geometry to guide architecture, sampling, and objective changes that can represent both neuronal diversity and within-neuron trial variability. This note records priorities; it does not initiate new runs.

Earlier discussions are available in the [exported conversation tree][chat-export]. The broader analysis history remains in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md).

[dynamic-geometry]: ../results/experiments/population_forecast/all_sessions_sua_mua_1s_200ms_geometry_10epochs/dynamic_umap/2024-12-10/dynamic_umap_panels.png
[embedding-activity]: ../results/experiments/neuron_tuning_profile/745502_2024-12-10/lick_timing_clusters_5min/learned_embedding_umap/trial_level/umap_activity_diagnostics.png
[embedding-metadata]: ../results/experiments/neuron_tuning_profile/745502_2024-12-10/lick_timing_clusters_5min/learned_embedding_umap/trial_level/umap_metadata_diagnostics.png
[embedding-time]: ../results/experiments/neuron_tuning_profile/745502_2024-12-10/lick_timing_clusters_5min/learned_embedding_umap/trial_level/trial_neuron_umap_by_recording_time.png
[mar31-groups]: ../results/experiments/neuron_tuning_profile/754313_2025-03-31/lick_timing_clusters_5min/condition_timing_clusters.png
[session-comparison]: ../results/experiments/neuron_tuning_profile/lick_timing_session_comparison/session_lag_comparison.png
[unit159]: ../results/experiments/neuron_tuning_profile/745502_2024-12-10/lick_timing_clusters_5min/unit159_similar_profiles.png
[changing-units]: ../results/experiments/neuron_tuning_profile/745502_2024-12-10/lick_timing_clusters_5min/changing_single_unit_examples.png
[dec10-groups]: ../results/experiments/neuron_tuning_profile/745502_2024-12-10/lick_timing_clusters_5min/condition_timing_clusters.png
[bout-psth]: ../results/experiments/neuron_tuning_profile/745502_2024-12-10/bout_onset_timing_clusters_5min/bout_onset_trial_psth_row_zscore.png
[shared-psth]: ../results/experiments/neuron_tuning_profile/745502_2024-12-10/bout_onset_timing_clusters_5min/psth_minus1_to_plus3s/bout_onset_psth_reference_598_order_shared_embedding.png
[shared-readout]: ../results/experiments/neuron_tuning_profile/745502_2024-12-10/lick_timing_clusters_5min/learned_embedding_umap/trial_level/embedding_clusters/reference_598_directions_1to3s/pooled/pooled_correlation_readout.png
[shared-metrics]: ../results/experiments/neuron_tuning_profile/745502_2024-12-10/lick_timing_clusters_5min/learned_embedding_umap/trial_level/embedding_clusters/reference_598_directions_1to3s/pooled/readout_metrics.csv
[shared-umap]: ../results/experiments/neuron_tuning_profile/745502_2024-12-10/lick_timing_clusters_5min/learned_embedding_umap/trial_level/embedding_clusters/reference_598_directions_1to3s/pooled/umap_shared_embedding_direction.png
[apr09-transfer]: ../results/experiments/neuron_tuning_profile/754313_2025-04-09/shared_dec10_direction_bout_psth/apr09_bout_psth_dec10_direction.png
[licking-598]: ../results/experiments/neuron_tuning_profile/745502_2024-12-10/cue_lick_trials/cue_lick_neuron_598_paired.png
[running-axis]: ../results/experiments/neuron_tuning_profile/745502_2024-12-10/running_bouts_shared_axis/running_onset_offset_shared_axis.png
[running-timeline]: ../results/experiments/neuron_tuning_profile/745502_2024-12-10/running_bouts_shared_axis/running_bouts_recording_timeline.png
[chat-export]: ../results/chat_export_2026-10-26/index.html
