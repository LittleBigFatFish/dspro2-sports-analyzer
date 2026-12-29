# DSPRO2 AI Project Canvas

Football Analyzer · Johan Roth and Timo Tran · Group 8 · Autumn 2026

This is our original [project canvas](ai_canvas.tex). The goals describe the plan at submission. See [results](../../README.md#results) for what we measured and the [data sheet](../datasheet/datasheet.md) for source and licence restrictions.

## Box 1 · Problem & Stakeholders

- **User** football coaches and match analysts at clubs with access to match footage but without professional tracking systems.
- **Decision** identify relevant match situations and tactical aspects to review and improve in subsequent training sessions.
- **Main outcome** automatically extract and visualize team possession from football video footage. Pass counting, goal detection and further tactical insights are intended extensions.

## Box 2 · Context & Project Type

This project combines Technology Development and Product Work.

- **Technology Development** develop and evaluate a computer vision pipeline that combines object detection, player tracking, team differentiation, optical flow and monocular depth estimation to extract meaningful football analytics.
- **Product Work** deliver a Streamlit-based prototype that allows users to upload football images and, progressively, video footage to visualize detected objects and derived match statistics.

## Box 3 · Describe the Data

- **Source** external only. Six third-party datasets: Football Image Dataset, Soccana V1, SoccerNet Tracking 2023, SoccerNet GSR 2025, MultiSports, SkillCorner Open Data (see data sheet for licences).
- **Formats** unstructured frames and video (440,231 frames, 2.27 million labelled boxes); structured tracking and events for 20 matches (SkillCorner).
- **Completeness** no dataset labels goals; team labels only in SoccerNet, GSR and SkillCorner; MultiSports boxes only the acting player.
- **Accuracy** audited per split and checked by eye. Soccana needed a class remap, squashed frames widened and 221 rotated frames dropped.
- **Timeliness** matches from 2012 to 2025, every version pinned by revision.

## Box 4 · ML Approach

- **Supervised Learning** object detection through transfer learning and fine-tuning of YOLO26n to identify players, balls and referees.
- **Unsupervised Learning** colour-based clustering of player appearances to distinguish between the two teams within a match.
- **Multi-Object Tracking** associate detected players across consecutive video frames to maintain consistent track identities.
- **Optical Flow and Monocular Depth Estimation** investigate player movement and spatial relationships using OpenCV and Ultralytics depth estimation.
- **Rule-Based Analytics** combine object positions, player tracks, team assignments and temporal information to estimate ball possession, count passes and explore additional tactical metrics.

## Box 5 · ML Pipeline

- **Collection** collect football images, broadcast footage, object annotations, tracking data and match events from six external datasets.
- **Preparation** harmonize object classes, correct inconsistent annotations, audit data quality and potential overlap between datasets, and establish reproducible training, validation and test splits.
- **Training** fine-tune YOLO26n on three different training datasets and evaluate the influence of dataset size and composition. Compare YOLOv8n, YOLO12n and YOLO26n under consistent benchmark conditions.
- **Inference and Post-Processing** detect and track football-related objects, distinguish teams through appearance-based clustering and derive ball possession using temporal rules. Investigate whether optical flow and monocular depth estimation provide additional information for tactical analysis.
- **Evaluation** evaluate object detection using mAP50, mAP50--95, Precision, Recall and inference speed. Assess derived football statistics quantitatively where reference data is available and through qualitative inspection otherwise.
- **Deployment** integrate the detection and analytics pipeline into a local Streamlit application that visualizes football footage, team assignments and derived match statistics.
- **Reproducibility** record dataset versions, model checkpoints, configurations, evaluation metrics, successful and unsuccessful experiments, and observed limitations.

## Box 6 · Success Definition

- **Technical metric** mAP50 of the fine-tuned YOLO26n on our shared test split. The ball class is reported separately, since all downstream analytics rely on it.
- **Stakeholder KPI** manual analysis time is reduced by at least 50% on selected football sequences, compared to counting passes, possession and goals by hand from the same footage.

## Box 7 · Risks & Guardrails

- **Risk level** for the stated local educational use, the team has identified no prohibited practice under Article 5 and no high-risk use under Article 6 and Annex III of the EU AI Act. Article 2 scope and intended use are reassessed before any wider deployment.
- **Privacy** shot-local IDs and jersey appearance are used, without biometric identification. Footage access and retention are restricted and the source licences respected.
- **Human oversight** a visibly free ball is distinguished from unknown control. The app shows coverage and lets a reviewer inspect ambiguous intervals.
- **Bias** errors are checked across camera views, ball visibility and kit similarity.

## Box 8 · Infrastructure

- **Strategy** on-premises, on Johan's and Timo's existing PCs with an RTX 5070 and an RTX 2080 Super. No cloud is used.
- **Justification** the model is small and training fits in a few GPU hours, so local hardware is enough and costs nothing. Some datasets prohibit redistribution, which is another reason to train locally: media and model weights stay on our machines.

## Box 9 · Costs & Timeline

- **Costs** the project relies exclusively on resources already available to Johan and Timo. Computational requirements, including GPU and CPU processing, are covered by our existing infrastructure. All datasets are available free of charge under specific licensing conditions, which permit their use within the scope of DSPRO2. Consequently, the project is not expected to incur any additional financial costs, excluding electricity consumption.
- **Timeline** the project is scheduled to be completed by the end of the module, with no additional time or extensions planned.

## Box 10 · Team & Next Steps

- **ML Engineers** Timo Tran and Johan Roth both, sharing the workload across data, training, evaluation and visualisation.
- **Individual** Johan is responsible for the repository, inference, the Streamlit app and depth estimation; Timo handles optical flow.
- **Project Owner and Domain Expert** shared. We make decisions together, sign off every submission as a pair, and combine our own football knowledge with feedback from our supervisor.
- **Next step** build the optical flow (Timo) and depth estimation (Johan) modules on top of the detector output, then derive the match analytics together.
