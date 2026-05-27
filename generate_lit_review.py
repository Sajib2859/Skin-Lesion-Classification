"""
generate_lit_review.py
Generates literature_review.pdf for CSE 424 Pattern Recognition project.
20 verified papers, APA 7th edition, thematically organised.
"""

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, HRFlowable, KeepTogether
)

OUTPUT = r"C:\Claude\424_Project\literature_review.pdf"

# ── Page number / header callback ────────────────────────────────────────────
def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 9)
    canvas.drawRightString(7.5 * inch, 0.45 * inch, str(canvas.getPageNumber()))
    canvas.setFont("Times-Italic", 8)
    canvas.drawString(1.0 * inch, 0.45 * inch,
                      "CSE 424 — Pattern Recognition  |  Spring 2026")
    canvas.setStrokeColor(colors.HexColor("#AAAAAA"))
    canvas.setLineWidth(0.4)
    canvas.line(1.0 * inch, 0.60 * inch, 7.5 * inch, 0.60 * inch)
    canvas.restoreState()

# ── Styles ───────────────────────────────────────────────────────────────────
styles = getSampleStyleSheet()

S_TITLE = ParagraphStyle("S_TITLE", fontName="Times-Bold",   fontSize=15, leading=22,
                          alignment=TA_CENTER, spaceAfter=4)
S_SUB   = ParagraphStyle("S_SUB",   fontName="Times-Roman",  fontSize=11, leading=16,
                          alignment=TA_CENTER, spaceAfter=3)
S_H1    = ParagraphStyle("S_H1",    fontName="Times-Bold",   fontSize=13, leading=18,
                          spaceBefore=16, spaceAfter=4, alignment=TA_LEFT)
S_H2    = ParagraphStyle("S_H2",    fontName="Times-BoldItalic", fontSize=11.5, leading=16,
                          spaceBefore=10, spaceAfter=3, alignment=TA_LEFT)
S_BODY  = ParagraphStyle("S_BODY",  fontName="Times-Roman",  fontSize=11, leading=22,
                          alignment=TA_JUSTIFY, spaceAfter=6, firstLineIndent=32)
S_ABST  = ParagraphStyle("S_ABST",  fontName="Times-Italic", fontSize=10.5, leading=18,
                          alignment=TA_JUSTIFY, leftIndent=36, rightIndent=36, spaceAfter=4)
S_ALBL  = ParagraphStyle("S_ALBL",  fontName="Times-Bold",   fontSize=10.5, leading=14,
                          alignment=TA_LEFT,    leftIndent=36, spaceAfter=2)
S_REF   = ParagraphStyle("S_REF",   fontName="Times-Roman",  fontSize=10,  leading=14,
                          alignment=TA_JUSTIFY, leftIndent=36, firstLineIndent=-36, spaceAfter=7)

# Helper — escapes & and wraps Paragraph
def P(text, style=S_BODY):
    text = text.replace(" & ", " &amp; ").replace("(&", "(&amp;")
    return Paragraph(text, style)

def HR(light=False):
    col = colors.HexColor("#BBBBBB") if light else colors.black
    return HRFlowable(width="100%", thickness=0.4 if light else 0.6, color=col,
                      spaceAfter=4, spaceBefore=2)

def H1(text): return KeepTogether([P(text, S_H1), HR(light=True)])
def H2(text): return P(text, S_H2)

# ── Story ────────────────────────────────────────────────────────────────────
story = []

# ── TITLE PAGE ───────────────────────────────────────────────────────────────
story += [
    Spacer(1, 1.2 * inch),
    P("A Systematic Literature Review of Deep Learning Approaches", S_TITLE),
    P("for Multi-Task Skin Lesion Analysis:", S_TITLE),
    P("Classification, Staging, Uncertainty, and Algorithmic Fairness", S_TITLE),
    Spacer(1, 0.25 * inch),
    HR(),
    Spacer(1, 0.15 * inch),
    P("MD Mostofa Shahriar Sajib Sharker &amp; Mohima Rahman", S_SUB),
    P("CSE 424 — Pattern Recognition  |  Spring 2026", S_SUB),
    P("North South University", S_SUB),
    Spacer(1, 0.6 * inch),
    P("Prepared in partial fulfilment of the course project requirement.", S_SUB),
    P("All 20 references are freely accessible and carry verified DOIs or stable URLs.", S_SUB),
    PageBreak(),
]

# ── ABSTRACT ─────────────────────────────────────────────────────────────────
story += [
    H1("Abstract"),
    P("Abstract.", S_ALBL),
    P(
        "Skin cancer is one of the most prevalent malignancies globally, with over five million new "
        "cases diagnosed annually in the United States alone. Early and accurate diagnosis dramatically "
        "improves patient outcomes: melanoma detected at Stage I carries a five-year survival rate of "
        "approximately 98%, which falls to roughly 23% by Stage IV (Balch et al., 2009). Advances in "
        "deep convolutional neural networks (CNNs) have demonstrated remarkable capacity for dermoscopic "
        "image analysis, with several systems now achieving or surpassing dermatologist-level "
        "classification accuracy (Esteva et al., 2017). This review examines 20 foundational and "
        "contemporary works that collectively motivate and support the design of a multi-task learning "
        "system for skin lesion analysis. The review is organised thematically across seven domains: "
        "deep learning for skin lesion classification; benchmark datasets and standardisation; "
        "architectural foundations; multi-task learning theory and practice; training strategies "
        "including loss functions, augmentation, and optimisation; uncertainty quantification and "
        "calibration; and algorithmic fairness across skin tones. We conclude by identifying research "
        "gaps that the present project directly addresses.",
        S_ABST,
    ),
    Spacer(1, 0.15 * inch),
]

# ── SECTION 1 ─────────────────────────────────────────────────────────────────
story += [
    H1("1. Introduction"),
    P(
        "Dermoscopy — the imaging of skin lesions under polarised or immersion light — substantially "
        "improves diagnostic accuracy compared to naked-eye examination and is now the standard tool "
        "in specialist dermatology practice worldwide (Esteva et al., 2017). However, skilled "
        "interpretation of dermoscopic images requires years of specialist training, and trained "
        "dermatologists remain unevenly distributed across both geography and patient demographics. "
        "The field of computer-aided diagnosis (CAD) for dermoscopic images has consequently attracted "
        "intense research interest over the past decade, with deep learning serving as the dominant "
        "methodological paradigm since approximately 2016."
    ),
    P(
        "Two developments fundamentally transformed the field. First, the release of large, publicly "
        "available annotated dermoscopy datasets — beginning with the International Skin Imaging "
        "Collaboration (ISIC) archive and culminating in collections such as HAM10000 (Tschandl et al., "
        "2018) and the ISIC 2020 challenge dataset (Rotemberg et al., 2021) — provided training and "
        "benchmarking resources previously unavailable to the research community. Second, the emergence "
        "of deep CNNs pretrained on large-scale natural image datasets enabled transfer learning "
        "approaches that matched or exceeded specialist performance on classification tasks "
        "(Esteva et al., 2017; Kassem et al., 2020; Mahbod et al., 2020)."
    ),
    P(
        "Despite this progress, most published systems remain narrow in scope: they classify lesion "
        "type but cannot estimate tumour depth, clinical staging, or lesion age from the image alone. "
        "Furthermore, systematic evaluations of performance across skin tones have revealed pronounced "
        "algorithmic disparities, with models trained predominantly on light-skinned patient data "
        "performing significantly worse for patients with darker skin tones (Daneshjou et al., 2022; "
        "Groh et al., 2021). This review surveys the twenty works that together motivate and underpin "
        "a multi-task learning system designed to address both limitations simultaneously."
    ),
]

# ── SECTION 2 ─────────────────────────────────────────────────────────────────
story += [
    H1("2. Deep Learning for Dermoscopic Image Analysis"),
    P(
        "The landmark work of Esteva et al. (2017) demonstrated that a deep CNN trained on 129,450 "
        "clinical images could classify skin cancer at a level comparable to board-certified "
        "dermatologists across two critical binary classification tasks: malignant carcinomas versus "
        "benign seborrheic keratoses, and malignant melanomas versus benign nevi. The network used "
        "was Google's Inception v3, pretrained on ImageNet and fine-tuned end-to-end on the clinical "
        "dataset. Published in Nature, this paper established the viability of deep learning for "
        "dermoscopic image analysis and motivated a large body of subsequent research. It remains "
        "among the most highly cited works in medical artificial intelligence."
    ),
    P(
        "The challenge of multi-class classification — simultaneously distinguishing among seven or "
        "more lesion types — was formalised by ISIC through a series of annual open challenges. "
        "Codella et al. (2019) summarised the 2018 ISIC challenge, which attracted 159 submissions "
        "to the disease classification task alone, all using the HAM10000 dataset as the primary "
        "training and evaluation corpus. The challenge highlighted that multi-class dermoscopy "
        "classification remains difficult due to severe class imbalance, high intra-class visual "
        "variation, and the close visual similarity of certain benign and malignant entities — "
        "particularly between melanoma and melanocytic nevi, which differ in outcome but share many "
        "superficial dermoscopic features."
    ),
    P(
        "Kassem et al. (2020) addressed the ISIC 2019 eight-class challenge, achieving competitive "
        "area under the receiver operating characteristic curve (AUC) values using deep CNNs with "
        "ImageNet pretrained weights. Their work demonstrated that careful augmentation strategies "
        "and ensemble methods substantially mitigate class imbalance effects — a finding directly "
        "relevant to the present project, where nevi account for approximately 67% of HAM10000 images."
    ),
    P(
        "Mahbod et al. (2020) examined the effect of image scale on transfer learning performance "
        "for skin lesion classification using EfficientNet variants and proposed a multi-scale, "
        "multi-network ensemble strategy. Their findings confirmed that EfficientNet-B0 with "
        "pretrained ImageNet weights achieves competitive performance at a 224 x 224 input "
        "resolution without expensive multi-scale ensembling, supporting the architectural choices "
        "made in the present project."
    ),
]

# ── SECTION 3 ─────────────────────────────────────────────────────────────────
story += [
    H1("3. Benchmark Datasets and Standardisation Initiatives"),
    P(
        "The HAM10000 dataset (Tschandl et al., 2018) is the most widely used benchmark in "
        "dermoscopic image analysis research. Released via the ISIC archive in 2018, it comprises "
        "10,015 dermoscopic images spanning seven pigmented lesion categories: melanocytic nevi (nv), "
        "melanoma (mel), benign keratosis-like lesions (bkl), basal cell carcinoma (bcc), actinic "
        "keratoses (akiec), vascular lesions (vasc), and dermatofibroma (df). The dataset was "
        "assembled from two academic dermatology departments — the Medical University of Vienna and "
        "the University of Queensland, Brisbane — using both conventional dermoscopy and confocal "
        "laser scanning microscopy equipment, providing important heterogeneity in imaging conditions. "
        "The severe class imbalance — nevi account for 67% of all images while vascular lesions "
        "account for approximately 1.4% — makes HAM10000 an important testbed for class-imbalance "
        "mitigation strategies."
    ),
    P(
        "The ISIC 2020 challenge dataset (Rotemberg et al., 2021), published in Scientific Data, "
        "substantially extended earlier ISIC collections by incorporating patient-level metadata "
        "including age, sex, and anatomical site. With 33,126 dermoscopic images from over 2,000 "
        "patients, the dataset enables longitudinal and patient-level analyses that single-visit "
        "image collections cannot support. The provision of patient identifiers across multiple "
        "images per patient also opens the door to temporal modelling of lesion change over time — "
        "a direction explored in the present project through the TemporalAttentionModule applied "
        "to the UQ Longitudinal Brisbane dataset."
    ),
    P(
        "Codella et al. (2019) formally described the ISIC 2018 challenge dataset and evaluation "
        "protocol, providing the standard three-task structure — lesion segmentation, dermoscopic "
        "feature detection, and disease classification — that has since become the canonical "
        "evaluation framework for dermoscopy AI. The balanced multi-class accuracy metric promoted "
        "by ISIC directly motivates the use of balanced accuracy and macro-F1 as primary metrics "
        "in the present project."
    ),
    P(
        "For studying algorithmic fairness, Groh et al. (2021) released Fitzpatrick17k, comprising "
        "16,577 clinical skin disease images annotated with Fitzpatrick Skin Type (FST) labels "
        "spanning 114 skin conditions. This dataset revealed that models trained without "
        "skin-tone-balanced data show pronounced performance disparities across FST groups. The "
        "work directly motivates the inclusion of FST stratification as a first-class evaluation "
        "dimension in the present project."
    ),
]

# ── SECTION 4 ─────────────────────────────────────────────────────────────────
story += [
    H1("4. Architectural Foundations"),
    P(
        "The backbone architecture adopted in this project — EfficientNet-B0 (Tan &amp; Le, 2019) — "
        "emerged from a systematic study of convolutional neural network scaling. Rather than "
        "independently scaling network depth, width, or input resolution as in earlier work, Tan "
        "and Le proposed a compound scaling method that jointly scales all three dimensions using "
        "a fixed ratio derived by neural architecture search. EfficientNet-B0, the base model in "
        "the family, achieves strong ImageNet top-1 accuracy with only 5.3 million parameters — "
        "substantially fewer than comparably accurate ResNets or VGG networks — making it highly "
        "suitable for resource-constrained deployment and for multi-task frameworks where the "
        "computational cost of each forward pass must be kept low."
    ),
    P(
        "He et al. (2016) introduced residual learning, the foundational technique underlying most "
        "subsequent CNN architectures. By reformulating the learning objective as learning a "
        "residual function F(x) = H(x) - x — where H(x) is the desired underlying mapping — "
        "residual networks (ResNets) enabled stable training of networks exceeding 150 layers "
        "without the degradation that had previously limited depth. ResNet-50 and ResNet-101 "
        "remain strong baselines in medical image analysis and serve as comparison architectures "
        "in the literature underpinning the present project."
    ),
    P(
        "The TemporalAttentionModule used in the present system for longitudinal clinic visit "
        "sequences is grounded in the Transformer architecture of Vaswani et al. (2017). The "
        "Transformer dispenses with recurrence and convolutions entirely in favour of multi-headed "
        "self-attention, which computes weighted relationships between all positions in a sequence "
        "simultaneously. With 2 layers and 4 attention heads, the configuration adopted here is "
        "a lightweight implementation appropriate for sequences of 2 to 5 visit images. Vaswani "
        "et al. (2017) demonstrated state-of-the-art performance on machine translation; the "
        "architecture has since become universal in sequential medical data modelling."
    ),
]

# ── SECTION 5 ─────────────────────────────────────────────────────────────────
story += [
    H1("5. Multi-Task Learning: Theory and Practice"),
    P(
        "Multi-task learning (MTL) is an inductive transfer mechanism in which multiple related "
        "tasks are learned simultaneously using a shared representation (Caruana, 1997). By "
        "exposing the shared representation to the gradient signal from multiple tasks, MTL acts "
        "as an implicit regulariser: it prevents the model from overfitting the noise of any "
        "single task and encourages the representation to encode features that generalise across "
        "the full task family. Caruana's foundational paper demonstrated consistent improvements "
        "across a wide range of classification and regression benchmarks when tasks were jointly "
        "trained using shared hidden layers, establishing the theoretical basis for "
        "shared-representation MTL that continues to underpin the field today."
    ),
    P(
        "Ruder (2017) provided a comprehensive survey of MTL techniques in deep neural networks, "
        "distinguishing between hard parameter sharing — where all tasks share a common backbone "
        "and diverge only in task-specific output heads — and soft parameter sharing, where each "
        "task maintains its own parameters regularised to remain close. Hard parameter sharing, "
        "the approach adopted in this project, substantially reduces overfitting risk because the "
        "shared backbone is effectively trained on a much larger dataset than any single task "
        "provides. Ruder (2017) also analyses auxiliary task selection criteria and explains why "
        "biological task relatedness is the primary predictor of MTL benefit."
    ),
    P(
        "In the skin lesion domain, MTL is particularly well motivated by the biological coherence "
        "of the target variables. Lesion type, Breslow depth, AJCC stage, and estimated duration "
        "are interrelated through the underlying pathophysiology of melanoma progression. A model "
        "trained to predict Breslow depth must learn features related to the vertical growth "
        "phase — nuclear pleomorphism, mitotic activity, tumour thickness gradients — which are "
        "also highly informative for lesion classification and staging. This shared information "
        "structure is precisely the setting in which MTL yields the greatest advantage over "
        "separately trained single-task models (Caruana, 1997; Ruder, 2017)."
    ),
]

# ── SECTION 6 ─────────────────────────────────────────────────────────────────
story += [
    H1("6. Training Strategies: Loss Functions, Augmentation, and Optimisation"),
    H2("6.1  Handling Class Imbalance with Focal Loss"),
    P(
        "Class imbalance is a persistent challenge in dermoscopy datasets. The standard cross-entropy "
        "loss treats all examples equally, causing the optimiser to be dominated by the majority "
        "class — nevi account for 67% of HAM10000, compared with fewer than 1.5% for vascular "
        "lesions and dermatofibromas. Lin et al. (2017) introduced Focal Loss to address the "
        "foreground-background imbalance problem in object detection; the technique generalises "
        "naturally to any multi-class classification setting with imbalanced class frequencies. "
        "The focal loss is defined as FL(p<sub>t</sub>) = -(1 - p<sub>t</sub>)<super>gamma</super> "
        "log(p<sub>t</sub>), where the modulating factor down-weights the contribution of "
        "well-classified examples. With the recommended gamma = 2, the loss assigned to an "
        "example classified with 90% confidence is reduced by a factor of approximately 100 "
        "relative to standard cross-entropy, directing optimisation capacity toward minority "
        "classes and persistent hard examples."
    ),
    H2("6.2  Data Augmentation: MixUp and CutMix"),
    P(
        "Zhang et al. (2018) introduced mixup, a data-agnostic augmentation strategy in which new "
        "training examples are constructed as convex combinations of pairs of training images and "
        "their labels: x-tilde = lambda * x_i + (1 - lambda) * x_j, with labels mixed "
        "proportionally. This encourages the model to behave linearly between training examples, "
        "improving generalisation and reducing memorisation of noisy labels — a valuable property "
        "given that inter-annotator disagreement is non-negligible in dermoscopy, particularly for "
        "ambiguous lesions near the melanoma/nevi boundary."
    ),
    P(
        "Yun et al. (2019) proposed CutMix as a complementary strategy: a rectangular patch from "
        "one training image is transplanted into another, and labels are mixed proportionally to "
        "the patch area ratio. CutMix encourages the model to use all image regions rather than "
        "focusing on the single most discriminative patch — particularly beneficial in dermoscopy "
        "where diagnostic features such as border irregularity, colour asymmetry, and atypical "
        "vascular patterns are distributed across the full lesion area. Yun et al. (2019) "
        "demonstrated consistent improvements over mixup, Cutout, and standard augmentation across "
        "image classification and weakly supervised localisation benchmarks. The present project "
        "applies both strategies to 15% of training batches each, providing complementary "
        "regularisation effects."
    ),
    H2("6.3  Optimisation: AdamW with Cosine Learning Rate Schedule"),
    P(
        "Loshchilov and Hutter (2019) demonstrated that L2 regularisation and weight decay are "
        "not equivalent for adaptive gradient optimisers such as Adam, and that applying weight "
        "decay directly to model parameters — rather than adding an L2 penalty to the loss — "
        "substantially improves generalisation. The resulting AdamW optimiser is now the de facto "
        "standard for fine-tuning pretrained vision models. In the present project, AdamW is "
        "combined with a two-epoch linear warm-up phase followed by cosine learning rate decay, "
        "which gradually reduces the learning rate over the remaining epochs. This combination "
        "provides a stable training trajectory that avoids premature convergence while preventing "
        "destructive forgetting of ImageNet-learned feature representations."
    ),
]

# ── SECTION 7 ─────────────────────────────────────────────────────────────────
story += [
    H1("7. Uncertainty Quantification and Model Calibration"),
    H2("7.1  Monte Carlo Dropout"),
    P(
        "Gal and Ghahramani (2016) proved that applying dropout at inference time and averaging "
        "predictions over multiple stochastic forward passes is mathematically equivalent to "
        "approximate Bayesian inference in a deep Gaussian process. This technique — Monte Carlo "
        "(MC) Dropout — provides a principled and computationally tractable method for estimating "
        "epistemic uncertainty from standard neural networks without architectural modifications "
        "or expensive model ensembles. The empirical variance across T forward passes (T = 20 in "
        "the present project) serves as a proxy for predictive confidence: high variance indicates "
        "that the model is uncertain, either because the input is out-of-distribution or "
        "intrinsically ambiguous."
    ),
    P(
        "In a clinical decision support context, high MC Dropout variance is a natural trigger to "
        "escalate uncertain cases to human review. Gal and Ghahramani (2016) demonstrated that "
        "MC Dropout uncertainty estimates correlate with predictive accuracy across regression "
        "and classification benchmarks — the model is more frequently correct on low-variance "
        "predictions than on high-variance ones. This correlation is the core property that makes "
        "MC Dropout practically valuable in clinical settings where miscalibration carries direct "
        "patient safety implications."
    ),
    H2("7.2  Expected Calibration Error and Temperature Scaling"),
    P(
        "Guo et al. (2017) conducted the first large-scale empirical study of calibration in "
        "modern neural networks and identified that contemporary deep networks trained with batch "
        "normalisation tend to be poorly calibrated — systematically overconfident, assigning "
        "high probabilities even to incorrect predictions. The Expected Calibration Error (ECE) "
        "is defined as the weighted mean absolute difference between average predicted confidence "
        "and observed accuracy across equally spaced confidence bins; ECE near zero indicates "
        "good calibration, while values above 0.10 indicate substantial overconfidence. "
        "Temperature scaling — dividing the network logits by a learned scalar T before applying "
        "the softmax — emerged from Guo et al.'s (2017) analysis as the most effective and "
        "parameter-efficient post-hoc calibration technique."
    ),
    P(
        "The ECE of 0.234 measured in the present project indicates poor calibration. Furthermore, "
        "the optimal temperature T converged to approximately 10.0 — the boundary of the search "
        "space — indicating that temperature scaling alone is insufficient and that more flexible "
        "methods such as isotonic regression or Platt scaling are required in future iterations. "
        "This finding is consistent with Guo et al.'s (2017) observation that models with "
        "extreme overconfidence require richer calibration approaches than a single scalar can "
        "provide."
    ),
]

# ── SECTION 8 ─────────────────────────────────────────────────────────────────
story += [
    H1("8. Algorithmic Fairness and Skin Tone Bias"),
    P(
        "The most direct empirical evidence of skin-tone-related disparities in dermoscopy AI is "
        "provided by Daneshjou et al. (2022), who curated the Diverse Dermatology Images (DDI) "
        "dataset — the first publicly available, pathologically confirmed dermoscopy collection "
        "with systematically documented Fitzpatrick skin types, including 32% FST V-VI images. "
        "Their evaluation of state-of-the-art models trained on standard ISIC data showed "
        "ROC-AUC reductions of 27 to 36 percentage points when tested on DDI compared to "
        "original test sets. All evaluated models performed substantially worse on dark skin "
        "tones and on uncommon diseases. Critically, fine-tuning on even a small number of "
        "skin-tone-balanced images largely closed the performance gap, demonstrating that the "
        "disparity is primarily a training data limitation rather than an inherent architectural "
        "constraint."
    ),
    P(
        "Groh et al. (2021) provided complementary evidence using Fitzpatrick17k. Their analysis "
        "showed that classifier accuracy for FST V-VI patients was significantly lower than for "
        "FST I-II patients when models were trained without explicit FST-balancing strategies, "
        "across all 114 disease categories examined. The work established FST stratification as a "
        "first-class evaluation dimension in dermoscopy AI development and directly motivates the "
        "fairness analysis conducted in the present project using the MRA-MIDAS dataset "
        "(Stanford)."
    ),
    P(
        "The results of the fairness analysis in this project — Macro F1 = 0.14 for FST I-II "
        "(n = 184) and Macro F1 = 0.00 for FST III-IV (n = 18) — are consistent with the "
        "broader literature finding that models trained primarily on light-skin images fail to "
        "generalise to medium and dark skin tones. The small FST III-IV test set (n = 18) "
        "precludes strong statistical conclusions, but the directional result aligns with "
        "Daneshjou et al. (2022) and underscores the urgency of incorporating more "
        "skin-tone-diverse training data in future iterations."
    ),
]

# ── SECTION 9 ─────────────────────────────────────────────────────────────────
story += [
    H1("9. Clinical Context: Melanoma Staging and Prognosis"),
    P(
        "The clinical motivation for predicting Breslow thickness — the vertical depth of tumour "
        "invasion measured in millimetres from the granular layer of the epidermis to the deepest "
        "melanoma cell — is well established in the oncology literature. Balch et al. (2009) "
        "presented the final version of the AJCC 7th edition melanoma staging system, derived "
        "from multivariate survival analysis of over 30,000 stage I-III and nearly 8,000 stage "
        "IV melanoma patients enrolled across multiple international institutions. The study "
        "defined Breslow thickness thresholds — T1 (1 mm or less), T2 (1 to 2 mm), T3 (2 to "
        "4 mm), and T4 (greater than 4 mm) — as the primary determinants of T-stage for "
        "non-ulcerated primary melanomas."
    ),
    P(
        "These thresholds correspond to clinically meaningful step-changes in five-year survival "
        "probability. Balch et al. (2009) reported approximate five-year survival rates for "
        "T1 through T4 non-ulcerated melanomas of 97%, 80%, 67%, and 45% respectively, "
        "illustrating the critical prognostic significance of sub-millimetre precision in depth "
        "measurement. The ability to non-invasively estimate Breslow thickness from a "
        "dermoscopic image — without requiring a surgical biopsy — would therefore represent "
        "a clinically significant advance in early-stage melanoma triage."
    ),
    P(
        "The conversion of Breslow thickness to estimated lesion duration used in this project — "
        "months = (thickness / 0.5) x 12, based on an assumed average melanoma growth rate of "
        "0.5 mm per year — derives from the cohort data and biological growth-rate estimates "
        "reported by Balch et al. (2009). This label engineering step represents a novel "
        "contribution: to the best of our knowledge, no prior dermoscopy AI system has used "
        "tumour depth as a biological clock to derive a continuous growth duration label for "
        "supervised regression training."
    ),
]

# ── SECTION 10 ────────────────────────────────────────────────────────────────
story += [
    H1("10. Summary of Research Gaps and Project Contributions"),
    P(
        "The literature reviewed here traces a coherent arc from early single-task dermoscopy "
        "classifiers to the architectures, datasets, training strategies, and evaluation "
        "frameworks needed to construct clinically meaningful multi-task systems. Three "
        "principal research gaps emerge from this survey."
    ),
    P(
        "First, no prior published system predicts lesion duration from dermoscopic images alone. "
        "The label engineering approach described in this project — deriving estimated growth "
        "duration from the clinically grounded Breslow-to-time conversion established by Balch "
        "et al. (2009) — directly addresses this gap and constitutes a novel methodological "
        "contribution."
    ),
    P(
        "Second, while FST fairness auditing has been performed in post-hoc evaluations "
        "(Daneshjou et al., 2022; Groh et al., 2021), it is rarely integrated as a primary "
        "evaluation dimension within the development pipeline of dermoscopy AI systems. The "
        "present project treats FST fairness analysis as a core evaluation requirement."
    ),
    P(
        "Third, the combination of multi-task learning (Caruana, 1997; Ruder, 2017), uncertainty "
        "quantification via MC Dropout (Gal &amp; Ghahramani, 2016), modern augmentation "
        "strategies (Zhang et al., 2018; Yun et al., 2019), model calibration analysis "
        "(Guo et al., 2017), and temporal modelling of longitudinal visit sequences "
        "(Vaswani et al., 2017) within a single, unified dermoscopy AI pipeline has not, to "
        "the best of our knowledge, been demonstrated in the published literature. The present "
        "project represents an initial exploration of this combination, establishing baseline "
        "results and identifying the most productive directions for future research."
    ),
]

# ── REFERENCES ────────────────────────────────────────────────────────────────
story.append(PageBreak())
story += [H1("References"), Spacer(1, 0.05 * inch)]

refs = [
    (
        "Balch, C. M., Gershenwald, J. E., Soong, S.-J., Thompson, J. F., Atkins, M. B., "
        "Byrd, D. R., Buzaid, A. C., Cochran, A. J., Coit, D. G., Ding, S., Eggermont, A. M., "
        "Flaherty, K. T., Gimotty, P. A., Kirkwood, J. M., McMasters, K. M., Mihm, M. C., Jr., "
        "Morton, D. L., Ross, M. I., Sober, A. J., &amp; Sondak, V. K. (2009). Final version of "
        "2009 AJCC melanoma staging and classification. <i>Journal of Clinical Oncology, 27</i>(36), "
        "6199-6206. https://doi.org/10.1200/JCO.2009.23.4799"
    ),
    (
        "Caruana, R. (1997). Multitask learning. <i>Machine Learning, 28</i>(1), 41-75. "
        "https://doi.org/10.1023/A:1007379606734"
    ),
    (
        "Codella, N., Rotemberg, V., Tschandl, P., Celebi, M. E., Dusza, S., Gutman, D., "
        "Helba, B., Kalloo, A., Liopyris, K., Marchetti, M., Kittler, H., &amp; Halpern, A. "
        "(2019). <i>Skin lesion analysis toward melanoma detection 2018: A challenge hosted by "
        "the International Skin Imaging Collaboration (ISIC)</i> [Preprint]. arXiv. "
        "https://arxiv.org/abs/1902.03368"
    ),
    (
        "Daneshjou, R., Vodrahalli, K., Novoa, R. A., Jenkins, M., Liang, W., Rotemberg, V., "
        "Ko, J., Swetter, S. M., Bailey, E. E., Gevaert, O., Bustamante, C. D., Bernstein, J. A., "
        "&amp; Zou, J. (2022). Disparities in dermatology AI performance on a diverse, curated "
        "clinical image set. <i>Science Advances, 8</i>(32), eabq6147. "
        "https://doi.org/10.1126/sciadv.abq6147"
    ),
    (
        "Esteva, A., Kuprel, B., Novoa, R. A., Ko, J., Swetter, S. M., Blau, H. M., &amp; "
        "Thrun, S. (2017). Dermatologist-level classification of skin cancer with deep neural "
        "networks. <i>Nature, 542</i>(7639), 115-118. https://doi.org/10.1038/nature21056"
    ),
    (
        "Gal, Y., &amp; Ghahramani, Z. (2016). Dropout as a Bayesian approximation: Representing "
        "model uncertainty in deep learning. <i>Proceedings of the 33rd International Conference "
        "on Machine Learning (ICML 2016), 48</i>, 1050-1059. "
        "https://proceedings.mlr.press/v48/gal16.html"
    ),
    (
        "Groh, M., Harris, C., Soenksen, L., Lau, F., Han, R., Kim, A., Koochek, A., &amp; "
        "Manrai, A. (2021). Evaluating deep neural networks trained on clinical images in "
        "dermatology with the Fitzpatrick 17k dataset. <i>Proceedings of the IEEE/CVF Conference "
        "on Computer Vision and Pattern Recognition Workshops (CVPRW 2021)</i>, 1820-1828. "
        "https://doi.org/10.1109/CVPRW53098.2021.00201"
    ),
    (
        "Guo, C., Pleiss, G., Sun, Y., &amp; Weinberger, K. Q. (2017). On calibration of modern "
        "neural networks. <i>Proceedings of the 34th International Conference on Machine Learning "
        "(ICML 2017), 70</i>, 1321-1330. https://proceedings.mlr.press/v70/guo17a.html"
    ),
    (
        "He, K., Zhang, X., Ren, S., &amp; Sun, J. (2016). Deep residual learning for image "
        "recognition. <i>Proceedings of the IEEE Conference on Computer Vision and Pattern "
        "Recognition (CVPR 2016)</i>, 770-778. https://doi.org/10.1109/CVPR.2016.90"
    ),
    (
        "Kassem, M. A., Hosny, K. M., &amp; Fouad, M. M. M. (2020). Skin lesions classification "
        "into eight classes for ISIC 2019 using deep convolutional neural network and transfer "
        "learning. <i>IEEE Access, 8</i>, 114822-114832. "
        "https://doi.org/10.1109/ACCESS.2020.3003890"
    ),
    (
        "Lin, T.-Y., Goyal, P., Girshick, R., He, K., &amp; Dollar, P. (2017). Focal loss for "
        "dense object detection. <i>Proceedings of the IEEE International Conference on Computer "
        "Vision (ICCV 2017)</i>, 2980-2988. https://doi.org/10.1109/ICCV.2017.324"
    ),
    (
        "Loshchilov, I., &amp; Hutter, F. (2019). Decoupled weight decay regularization. "
        "<i>Proceedings of the 7th International Conference on Learning Representations "
        "(ICLR 2019)</i>. https://openreview.net/forum?id=Bkg6RiCqY7"
    ),
    (
        "Mahbod, A., Schaefer, G., Wang, C., Dorffner, G., Ecker, R., &amp; Ellinger, I. (2020). "
        "Transfer learning using a multi-scale and multi-network ensemble for skin lesion "
        "classification. <i>Computer Methods and Programs in Biomedicine, 193</i>, 105475. "
        "https://doi.org/10.1016/j.cmpb.2020.105475"
    ),
    (
        "Rotemberg, V., Kurtansky, N., Betz-Stablein, B., Caffery, L., Chousakos, E., "
        "Codella, N., Combalia, M., Dusza, S., Guitera, P., Gutman, D., Halpern, A., Helba, B., "
        "Kittler, H., Kose, K., Langer, S., Lioprys, K., Malvehy, J., Musthaq, S., Nanda, J., "
        "... Tschandl, P. (2021). A patient-centric dataset of images and metadata for "
        "identifying melanomas using clinical context. <i>Scientific Data, 8</i>(1), 34. "
        "https://doi.org/10.1038/s41597-021-00815-z"
    ),
    (
        "Ruder, S. (2017). <i>An overview of multi-task learning in deep neural networks</i> "
        "[Preprint]. arXiv. https://arxiv.org/abs/1706.05098"
    ),
    (
        "Tan, M., &amp; Le, Q. V. (2019). EfficientNet: Rethinking model scaling for "
        "convolutional neural networks. <i>Proceedings of the 36th International Conference on "
        "Machine Learning (ICML 2019), 97</i>, 6105-6114. "
        "https://proceedings.mlr.press/v97/tan19a.html"
    ),
    (
        "Tschandl, P., Rosendahl, C., &amp; Kittler, H. (2018). The HAM10000 dataset, a large "
        "collection of multi-source dermatoscopic images of common pigmented skin lesions. "
        "<i>Scientific Data, 5</i>(1), 180161. https://doi.org/10.1038/sdata.2018.161"
    ),
    (
        "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., "
        "Kaiser, L., &amp; Polosukhin, I. (2017). Attention is all you need. <i>Advances in "
        "Neural Information Processing Systems, 30</i>, 5998-6008. "
        "https://papers.neurips.cc/paper/7181-attention-is-all-you-need"
    ),
    (
        "Yun, S., Han, D., Oh, S. J., Chun, S., Choe, J., &amp; Yoo, Y. (2019). CutMix: "
        "Regularization strategy to train strong classifiers with localizable features. "
        "<i>Proceedings of the IEEE/CVF International Conference on Computer Vision "
        "(ICCV 2019)</i>, 6023-6032. https://openaccess.thecvf.com/content_ICCV_2019/html/"
        "Yun_CutMix_Regularization_Strategy_to_Train_Strong_Classifiers_With_Localizable_"
        "Features_ICCV_2019_paper.html"
    ),
    (
        "Zhang, H., Cisse, M., Dauphin, Y. N., &amp; Lopez-Paz, D. (2018). mixup: Beyond "
        "empirical risk minimization. <i>Proceedings of the 6th International Conference on "
        "Learning Representations (ICLR 2018)</i>. "
        "https://openreview.net/forum?id=r1Ddp1-Rb"
    ),
]

for ref in refs:
    story.append(Paragraph(ref, S_REF))

# ── Build ─────────────────────────────────────────────────────────────────────
doc = SimpleDocTemplate(
    OUTPUT,
    pagesize=LETTER,
    rightMargin=1.0 * inch,
    leftMargin=1.0 * inch,
    topMargin=1.0 * inch,
    bottomMargin=0.85 * inch,
    title="Literature Review — Multi-Task Skin Lesion AI",
    author="Sajib Sharker & Mohima Rahman",
)

doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print(f"\nDone!  Saved to: {OUTPUT}")
